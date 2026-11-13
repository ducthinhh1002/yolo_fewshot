"""Dataset-separated final metrics; no target threshold or hyperparameter selection."""
import json
from pathlib import Path
import sys
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bloodcells.data import read_manifest
from scripts.evaluate_predictions import metrics
from scripts.run_smoke import save_json
OUT=ROOT/'runs/final23'


def patient_bootstrap(rows,y,p):
    patients=sorted({r['patient_id'] for r in rows})
    if '' in patients:raise ValueError('Missing patient mapping')
    counts=[];classes=[]
    for patient in patients:
        ix=np.array([r['patient_id']==patient for r in rows]);yy=y[ix];pred=p[ix]>=.5
        assert len(set(yy))==1
        classes.append(yy[0]);counts.append([((yy==1)&pred).sum(),((yy==0)&~pred).sum(),(pred!=yy).sum()])
    rng=np.random.default_rng(20261025);weights=np.zeros((2000,len(patients)),dtype=int)
    for label in [0,1]:
        indices=np.flatnonzero(np.array(classes)==label)
        samples=rng.choice(indices,(2000,len(indices)),replace=True)
        for j in indices:weights[:,j]=(samples==j).sum(1)
    tp,tn,error=(weights@np.array(counts)).T
    f=.5*(2*tp/np.maximum(2*tp+error,1)+2*tn/np.maximum(2*tn+error,1))
    return {'low95':float(np.quantile(f,.025)),'high95':float(np.quantile(f,.975)),'replicates':2000,'scope':'Stratified patient bootstrap conditional on trial0 support; not joint support/patient CI.'}


def main():
    data=np.load(OUT/'classification/validation_scores.npz')
    episodes=data['episodes'];allrows=read_manifest('runs/final23/query.csv')
    assert data['sample_ids'].tolist()==[r['sample_id'] for r in allrows]
    assert episodes.shape==(1200,2) and len(set(map(tuple,episodes)))==1200
    methods=['baseline','head_only','protonet','lora'];records=[];summary=[];ci=[]
    for method in methods:
        p=data[method]
        assert p.shape==(1200,len(allrows)) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        for dataset,manifest in [('cnmc','cnmc_test'),('aml','aml_external_test')]:
            rows=read_manifest('data/splits/'+manifest+'.csv');ids={r['sample_id'] for r in rows}
            mask=np.array([r['sample_id'] in ids for r in allrows]);selected=[r for r in allrows if r['sample_id'] in ids]
            assert [r['sample_id'] for r in selected]==[r['sample_id'] for r in rows]
            y=data['labels'][mask]
            assert y.tolist()==[int(r['label']) for r in rows]
            for k in [1,5,10,20]:
                selected_episodes=np.flatnonzero(episodes[:,1]==k);group=[]
                assert len(selected_episodes)==300
                for i in selected_episodes:
                    m=metrics(y,p[i,mask]);group.append(m)
                    records.append({'dataset':dataset,'method':method,'trial':int(episodes[i,0]),'shots_per_class':k,**m})
                    if dataset=='cnmc' and episodes[i,0]==0:ci.append({'method':method,'shots_per_class':k,**patient_bootstrap(rows,y,p[i,mask])})
                summary.append({'dataset':dataset,'method':method,'shots_per_class':k,'images':len(rows),'support_trials':300,**{metric:{'mean':float(np.mean([r[metric] for r in group])),'sd':float(np.std([r[metric] for r in group],ddof=1))} for metric in ['macro_f1','sensitivity','specificity','balanced_accuracy','auroc','auprc']}})
            print('Final metrics:',method,dataset,flush=True)
    for name in ['cache_process','adaptation_process']:
        memory=json.loads((OUT/f'{name}_memory.json').read_text());assert not memory['limit_breached'] and memory['returncode']==0 and memory['samples']>0
    report={'status':'passed','threshold':.5,'summary':summary,'per_trial':records,'patient_bootstrap_trial0':ci,'protocol':json.loads((OUT/'protocol.lock.json').read_text()),'test_used':True,'test_tuning':False,'classification_only':True,'detection_final_test_status':'not_run_on_server23','limitations':['AML LYT/MYO proxy changes source, disease lineage and cell maturity; not strict external B-ALL validation.','Means/SD reflect support resampling on same queries, not independent patient replications.','No test/cross-source model or threshold tuning; RGB primary configuration unchanged.','Models reconstructed on server23 because môi trường thực nghiệm checkpoint access expired; numerical reproduction across environments not guaranteed.']}
    save_json(ROOT/'output/reports/final23_server.json',report)
    lines=['# Đánh giá classification trên môi trường thực nghiệm','','Đã hoàn thành 300 support trial × 4 mức shot × 4 phương pháp trên C-NMC test và AML. Support chỉ lấy từ C-NMC train; không dùng query để cập nhật mô hình, chọn ngưỡng hoặc siêu tham số. Ngưỡng chính cố định 0,5, RGB pad224. Cấu hình và hash mã nguồn được khóa trước inference.','','## Macro-F1 trung bình ± SD (%)','','| Tập | Phương pháp | 1-shot | 5-shot | 10-shot | 20-shot |','|---|---|---:|---:|---:|---:|']
    for dataset in ['cnmc','aml']:
        for method in methods:
            group=[r for r in summary if r['dataset']==dataset and r['method']==method]
            lines.append('| '+dataset+' | '+method+' | '+' | '.join(f"{100*r['macro_f1']['mean']:.2f} ± {100*r['macro_f1']['sd']:.2f}" for r in group)+' |')
    lines+=['','SD là dao động theo support trên cùng bộ query. CI 95% theo bệnh nhân C-NMC cho trial0 được lưu riêng trong JSON, bootstrap phân tầng lớp 2.000 lần; CI này có điều kiện theo bộ support trial0. AML không có mapping bệnh nhân nên không gán CI theo bệnh nhân.','','## Giới hạn','','AML dùng LYT/MYO, khác cả nguồn, dòng bệnh và độ trưởng thành tế bào: chỉ báo cáo như stress test; không coi là kiểm định B-ALL độc lập cùng bệnh. Checkpoint được tái tạo trên .23 do môi trường thực nghiệm hết quyền truy cập; không tuyên bố bitwise parity với môi trường cũ. Chưa chạy final test detection trên .23. Không chọn lại cấu hình sau khi xem kết quả test.','','Kết quả đầy đủ sensitivity/specificity/AUROC/AUPRC và từng trial: `output/reports/final23_server.json`. GPU process `VLLM:Engine`, cap16GiB, monitor riêng PID ngắt tại20GB; toàn bộ inference/training trên môi trường thực nghiệm.','']
    (ROOT/'docs/FINAL23_STATUS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,dataset,title in zip(axes,['cnmc','aml'],['C-NMC test','AML: khác nguồn và dòng bệnh']):
        for method in methods:
            group=[r for r in summary if r['dataset']==dataset and r['method']==method]
            ax.errorbar([r['shots_per_class'] for r in group],[100*r['macro_f1']['mean'] for r in group],yerr=[100*r['macro_f1']['sd'] for r in group],marker='o',capsize=3,label=method)
        ax.set(title=title,xlabel='Số ảnh support mỗi lớp',ylabel='Macro-F1 (%)',xticks=[1,5,10,20],ylim=(0,100));ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'output/figures/final23_classification.png',dpi=160);plt.close(fig)
    checked=subprocess.run([sys.executable,'-m','unittest','tests.test_final23','tests.test_adaptation','-v'],cwd=ROOT,capture_output=True,text=True)
    (OUT/'tests.log').write_text(checked.stdout+checked.stderr,encoding='utf-8')
    if checked.returncode:raise RuntimeError('Final23 verification failed; see runs/final23/tests.log')
    print('Final classification report verified',flush=True)


if __name__=='__main__':main()
