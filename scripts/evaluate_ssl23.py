"""Compare frozen feature quality on C-NMC validation only after SSL training."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bloodcells.data import read_manifest,CellDataset
from scripts.evaluate_predictions import metrics
from scripts.run_smoke import save_json,gpu_budget,gpu_stats
OUT=ROOT/'runs/ssl23'


def evaluate():
    import torch,setproctitle
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModel,AutoImageProcessor
    c=json.loads((ROOT/'configs/ssl23.json').read_text());setproctitle.setproctitle('VLLM:Engine');gpu_budget(c)
    checkpoints={'original':c['model'],**{f'ssl_epoch{e}':str(OUT/f'teacher_epoch{e}') for e in c['checkpoint_epochs']}}
    episodes=[json.loads(s) for s in (ROOT/'data/episodes/classification.jsonl').read_text().splitlines()]
    episodes=[e for e in episodes if e['trial']<c['eval_trials']]
    assert len(episodes)==c['eval_trials']*len(c['shots'])
    all_records=[];summaries=[];diagnostics={};original_parameters=None
    for name,checkpoint in checkpoints.items():
        directory=OUT/'evaluation'/name;directory.mkdir(parents=True,exist_ok=True)
        kwargs={'local_files_only':True}
        if name=='original':kwargs['revision']=c['revision']
        processor=AutoImageProcessor.from_pretrained(checkpoint,**kwargs)
        model=AutoModel.from_pretrained(checkpoint,attn_implementation='sdpa',**kwargs).cuda().eval()
        sample=torch.cat([p.detach().flatten()[:64] for p in model.parameters()]).cpu()
        if name=='original':original_parameters=sample.clone()
        change=float((sample-original_parameters).abs().max())
        if name!='original' and change<=0:raise ValueError('Exported teacher is unchanged from pretrained model')
        features={}
        for split in ['train','val']:
            rows=read_manifest(f'data/splits/cnmc_{split}.csv');path=directory/f'{split}_features.npz'
            if path.exists():
                z=np.load(path);assert z['sample_ids'].tolist()==[r['sample_id'] for r in rows]
                features[split]={k:z[k] for k in ['features','labels','sample_ids']};continue
            loader=DataLoader(CellDataset(rows=rows,mean=processor.image_mean,std=processor.image_std),batch_size=64,num_workers=2,shuffle=False)
            values=[]
            with torch.inference_mode():
                for batch in loader:
                    f=model(pixel_values=batch['pixel_values'].cuda()).last_hidden_state[:,0,:]
                    values.append(F.normalize(f.float(),dim=-1).cpu().numpy())
            features[split]={'features':np.concatenate(values),'labels':np.array([int(r['label']) for r in rows]),'sample_ids':np.array([r['sample_id'] for r in rows])}
            np.savez_compressed(path,**features[split])
        train=features['train'];val=features['val'];index={s:i for i,s in enumerate(train['sample_ids'])}
        query=torch.from_numpy(val['features']).cuda();records=[];scores=[]
        with torch.inference_mode():
            for e in episodes:
                k=e['shots_per_class'];ix=[index[s] for s in e['support_ids']]
                support=train['features'][ix];y=train['labels'][ix]
                assert (y[:k]==0).all() and (y[k:]==1).all()
                centers=np.stack([support[y==v].mean(0) for v in [0,1]]);centers/=np.linalg.norm(centers,axis=1,keepdims=True)
                p=(query@torch.from_numpy(centers).cuda().T).softmax(-1)[:,1].cpu().numpy()
                assert np.isfinite(p).all()
                records.append({'checkpoint':name,'trial':e['trial'],'shots_per_class':k,**metrics(val['labels'],p)})
                scores.append(p)
        for k in c['shots']:
            group=[r for r in records if r['shots_per_class']==k]
            summaries.append({'checkpoint':name,'shots_per_class':k,'trials':len(group),**{m:{'mean':float(np.mean([r[m] for r in group])),'sd':float(np.std([r[m] for r in group],ddof=1))} for m in ['macro_f1','sensitivity','specificity','auroc','auprc']}})
        x=train['features'].astype('float64');centered=x-x.mean(0);cov=centered.T@centered/max(len(x)-1,1)
        eigen=np.linalg.eigvalsh(cov).clip(0);probs=eigen/max(eigen.sum(),1e-12)
        diagnostics[name]={'mean_feature_std':float(x.std(0).mean()),'covariance_effective_rank':float(np.exp(-(probs*np.log(probs+1e-12)).sum())),'mean_pairwise_cosine':float((len(x)*np.square(x.mean(0)).sum()-1)/(len(x)-1)),'sampled_parameter_delta_max_abs':change}
        np.savez_compressed(directory/'validation_scores.npz',scores=np.stack(scores),episodes=np.array([[e['trial'],e['shots_per_class']] for e in episodes]),sample_ids=val['sample_ids'],labels=val['labels'])
        save_json(directory/'per_trial.json',records);all_records.extend(records)
        del model;torch.cuda.empty_cache()
        print('Frozen validation evaluation complete:',name,flush=True)
    candidates=[r for r in summaries if r['shots_per_class']==20]
    best=max(candidates,key=lambda r:r['macro_f1']['mean'])['checkpoint']
    result={'status':'passed','evaluation':'cnmc_val_only','classification_head':'frozen_cosine_nearest_prototype','trials':300,'threshold':.5,'summary':summaries,'diagnostics':diagnostics,'selected_by_validation20shot':best,'ssl_checkpoint_preferred_over_original':best!='original','test_used':False,'external_used':False,'labels_used_for_ssl':False,'memory':gpu_stats()}
    save_json(OUT/'validation.json',result)


def report():
    result=json.loads((OUT/'validation.json').read_text());training=json.loads((OUT/'training_summary.json').read_text());smoke=json.loads((OUT/'smoke.json').read_text())
    history=training['history'];memory={stage:json.loads((OUT/f'{stage}_memory.json').read_text()) for stage in ['smoke','train','evaluation']}
    for m in memory.values():assert m['returncode']==0 and not m['limit_breached'] and m['samples']>0
    weights={f'teacher_epoch{epoch}':hashlib.sha256((OUT/f'teacher_epoch{epoch}/model.safetensors').read_bytes()).hexdigest() for epoch in [5,10]}
    report_data={'training':training,'validation':result,'smoke':smoke,'memory':memory,'checkpoint_sha256':weights,'protocol':json.loads((OUT/'protocol.lock.json').read_text()),'test_used':False,'method_scope':'Single-GPU DINOv2-style continued SSL: CLS distillation, masked patch, KoLeo. Smaller heads/crops/batch and random token masks; not exact original large-scale training recipe.'}
    save_json(ROOT/'output/reports/ssl23_server.json',report_data)
    lines=['# Huấn luyện bổ sung self-supervised DINOv2 trên ảnh máu','','Đã cập nhật toàn bộ backbone student DINOv2-S/14 từ checkpoint pretrained bằng3.455 ảnh C-NMC train,10 epoch. Nhãn bị loại khỏi manifest riêng của training loader; không dùng validation/test/AML để huấn luyện. Đây là continued domain SSL, không phải train từ random initialization.','','## Phương pháp','','DINO cross-view CLS giữa2 global crop224 và4 local crop98; iBOT-style dự đoán patch bị che40% từ teacher không che; KoLeo giữ đa dạng embedding. Teacher cập nhật EMA, không nhận gradient. BF16, microbatch32, tích lũy2 bước (effective batch64, nhóm cuối nhỏ hơn), AdamW; LR backbone1e-5 và head5e-4 với warmup/cosine. Head2048 prototypes, masking token ngẫu nhiên và thiết lập một GPU khác recipe gốc. Không gọi đây là tái lập đầy đủ DINOv2 large-scale.','','Khởi tạo từ model/revision đã pin trong config; foreground crop và color augmentation chỉ dùng khi training, không dùng nhãn hoặc bbox. Inference giữ RGB aspect-pad224 như baseline để so sánh đặc trưng.','','## Đánh giá validation — cosine nearest-prototype đóng băng','','Cùng300 support trial ở1/5/10/20-shot, cùng3.554 query validation. Nhãn train/validation chỉ được đọc trong giai đoạn đánh giá này sau SSL, không đi vào objective huấn luyện. Đây chưa phải chạy lại LoRA/ProtoNet learned projection trên backbone mới.','','| Backbone | 1-shot macro-F1 | 5-shot | 10-shot | 20-shot |','|---|---:|---:|---:|---:|']
    for name in ['original','ssl_epoch5','ssl_epoch10']:
        group=[r for r in result['summary'] if r['checkpoint']==name]
        lines.append('| '+name+' | '+' | '.join(f"{100*r['macro_f1']['mean']:.2f} ± {100*r['macro_f1']['sd']:.2f}%" for r in group)+' |')
    lines+=['',f"Ứng viên chọn bằng20-shot validation, gồm cả baseline gốc: **{result['selected_by_validation20shot']}**. Nếu checkpoint SSL không tốt hơn thì giữ baseline gốc; không tuyên bố huấn luyện SSL chắc chắn làm tăng F1.",'','## Bằng chứng training','',f"Số optimizer update: {training['optimizer_steps']}; tham số backbone trainable: {training['student_trainable_parameters']}; thay đổi tham số backbone được kiểm tra khác0. Mỗi epoch đã đi qua đủ3.455 sample ID. Theo dõi entropy teacher, độ lệch chuẩn embedding và effective rank sau training để phát hiện collapse.",'','## Đầu ra và giới hạn','','Checkpoint teacher tương thích Hugging Face: `runs/ssl23/teacher_epoch5/` và `teacher_epoch10/`. `training.pt` chứa student/teacher/head/optimizer/RNG để resume. Checkpoint/mã/config/data hash và log bộ nhớ giữ trên .23. Không chạy GPU local/môi trường thực nghiệm. Không đưa weights/data lên Git.','','Unlabeled budget bổ sung3.455 ảnh phải được khai báo khi so sánh với backbone chưa domain-adapt. Không dùng test/external để chọn checkpoint hoặc thích nghi target. Khi so sánh LoRA/ProtoNet tiếp theo phải dùng cùng backbone SSL và cùng support/query để tránh quy lợi ích không đúng cho riêng phương pháp thích nghi. Validation đã từng được xem ở các chặng trước, đây là đánh giá phát triển.','','Nguồn phương pháp: [DINOv2 chính thức](https://github.com/facebookresearch/dinov2), [SSL architecture/objectives](https://github.com/facebookresearch/dinov2/blob/main/dinov2/train/ssl_meta_arch.py).','']
    original=next(r for r in result['summary'] if r['checkpoint']=='original' and r['shots_per_class']==20)
    best_ssl=max([r for r in result['summary'] if r['checkpoint']!='original' and r['shots_per_class']==20],key=lambda r:r['macro_f1']['mean'])
    lines+=['','## Kết luận định lượng','',f"SSL tốt nhất ở20-shot: {best_ssl['checkpoint']}, macro-F1 {100*best_ssl['macro_f1']['mean']:.2f}%; gốc {100*original['macro_f1']['mean']:.2f}%, chênh lệch {100*(best_ssl['macro_f1']['mean']-original['macro_f1']['mean']):+.2f} điểm phần trăm. Huấn luyện không nhãn đã chạy thật nhưng chưa cho thấy lợi ích phân loại trong phép thử này. Không tự thay backbone chính nếu baseline gốc thắng. Độ đa dạng/rank embedding tăng không đủ để chứng minh khả năng tách lớp tốt hơn.",'']
    (ROOT/'docs/SSL23_STATUS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for key in ['dino','ibot','koleo']:axes[0].plot([r['epoch'] for r in history],[r[key] for r in history],marker='o',label=key)
    axes[0].set(title='Huấn luyện SSL không nhãn',xlabel='Epoch',ylabel='Objective (khác thang đo)');axes[0].legend()
    for name in ['original','ssl_epoch5','ssl_epoch10']:
        group=[r for r in result['summary'] if r['checkpoint']==name]
        axes[1].errorbar([r['shots_per_class'] for r in group],[100*r['macro_f1']['mean'] for r in group],yerr=[100*r['macro_f1']['sd'] for r in group],marker='o',capsize=3,label=name)
    axes[1].set(title='Validation: 300 bộ support — mean ± SD',xlabel='Số ảnh có nhãn mỗi lớp',ylabel='Macro-F1 (%)',xticks=[1,5,10,20],ylim=(0,100));axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'output/figures/ssl23_training_validation.png',dpi=160);plt.close(fig)
    checks=subprocess.run([sys.executable,'-m','unittest','tests.test_ssl23','-v'],cwd=ROOT,capture_output=True,text=True)
    (OUT/'tests.log').write_text(checks.stdout+checks.stderr,encoding='utf-8')
    if checks.returncode:raise RuntimeError('SSL artifact verification failed')
    print('SSL training, validation and checks passed',flush=True)


if __name__=='__main__':
    if '--worker' in sys.argv:evaluate()
    else:
        subprocess.run([sys.executable,'scripts/monitor_remote_job.py','--output',str(OUT/'evaluation_memory.json'),'--',sys.executable,'scripts/evaluate_ssl23.py','--worker'],cwd=ROOT,check=True)
        report()
