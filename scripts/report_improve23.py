"""Keep full-supervision and few-shot comparisons distinct; report follow-up honestly."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_smoke import save_json
OUT=ROOT/'runs/improve23'


def evaluation(case,split):return json.loads((OUT/case/split/'evaluation.json').read_text())['results'][0]


def aggregate(rows):
    return {metric:{'mean':float(np.mean([r[metric] for r in rows])),'sd':float(np.std([r[metric] for r in rows],ddof=1)) if len(rows)>1 else None} for metric in ['ap50','ap_50_95','tp_conf025_iou05','fp_conf025_iou05','fn_conf025_iou05']}


def main():
    config=json.loads((ROOT/'configs/improve23.json').read_text());cases=['full205']+[f'few20_trial{t}' for t in config['trials']]
    infos={case:json.loads((OUT/case/'fit.json').read_text()) for case in cases}
    rows=[];memories=[]
    for case in cases:
        for split in ['val','test']:
            d=json.loads((OUT/case/split/'result.json').read_text())
            assert d['status']=='passed' and d['test_used']==(split=='test')
            support=d['records'][0]['support_ids'];assert len(support)==(205 if case=='full205' else 20)
            assert d['records'][0]['annotated_wbc_boxes']==(214 if case=='full205' else 20)
            assert not set(support)&set(d['records'][0]['query_ids'])
            rows.append({'case':case,'split':split,**evaluation(case,split)})
        for action in ['fit','test']+([] if case=='full205' else ['reference']):
            m=json.loads((OUT/case/f'{action}_memory.json').read_text());assert m['returncode']==0 and not m['limit_breached'] and m['samples']>0
            memories.append({'case':case,'action':action,**m})
    old_test=[];old_val=[]
    for trial in config['trials']:
        old=json.loads((ROOT/f'runs/detection23/trial{trial}/yolo_matched/evaluation.json').read_text())
        old_test.append(next(r for r in old['results'] if r['shots_per_class']==20))
        old_val.append(evaluation(f'few20_trial{trial}','reference15_val'))
    comparisons={}
    for split,old in [('val',old_val),('test',old_test)]:
        new=[r for r in rows if r['split']==split and r['case']!='full205']
        comparisons[split]={'few20_epoch15_final':aggregate(old),'few20_long_best_validation':aggregate(new),'full205_long_best_validation':aggregate([r for r in rows if r['split']==split and r['case']=='full205'])}
    report={'status':'passed','config':config,'training':infos,'comparison':comparisons,'per_case_metrics':rows,'memory':memories,'test_scope':'exploratory_followup_previously_inspected_BCCD_test','test_used_for_selection':False,'selection':json.loads((OUT/'selection.lock.json').read_text()),'limitations':['Full205 uses more target labels and is not a fair K-shot comparator.','Longer few-shot also selects best validation checkpoint, unlike old fixed final15; improvements cannot be attributed to epoch count alone.','Five few-shot trials; full205 is one seed. No patient IDs for BCCD.','BCCD detects WBC, not malignant cells. Test previously inspected, so follow-up test is exploratory.']}
    save_json(ROOT/'output/reports/improve23_server.json',report)
    lines=['# Cải thiện YOLO: đủ dữ liệu và huấn luyện lâu hơn','','Lượt trước giới hạn mỗi trial ở20 ảnh support và15 epoch; không phải mô hình train toàn bộ dữ liệu. Lượt này tối đa100 epoch, early stopping patience20 và lấy checkpoint tốt nhất trên validation; không chọn bằng test.','','## Validation — cơ sở chọn checkpoint','','| Nhánh | Số ảnh train | AP50 | AP50–95 |','|---|---:|---:|---:|']
    labels={'few20_epoch15_final':('Few-shot cũ: cuối epoch15',20),'few20_long_best_validation':('Few-shot mới: train lâu + best-val',20),'full205_long_best_validation':('Đủ dữ liệu: train lâu + best-val',205)}
    for key,r in comparisons['val'].items():
        label,n=labels[key];lines.append(f"| {label} | {n} | {100*r['ap50']['mean']:.2f}% | {100*r['ap_50_95']['mean']:.2f}% |")
    lines+=['','## Test — đánh giá bổ sung, tập đã từng xem','','| Nhánh | AP50 | AP50–95 | TP | FP | FN |','|---|---:|---:|---:|---:|---:|']
    for key,r in comparisons['test'].items():
        label,_=labels[key];lines.append(f"| {label} | {100*r['ap50']['mean']:.2f}% | {100*r['ap_50_95']['mean']:.2f}% | {r['tp_conf025_iou05']['mean']:.1f} | {r['fp_conf025_iou05']['mean']:.1f} | {r['fn_conf025_iou05']['mean']:.1f} |")
    delta=100*(comparisons['val']['few20_long_best_validation']['ap50']['mean']-comparisons['val']['few20_epoch15_final']['ap50']['mean'])
    lines+=['',f'Few-shot cùng20 ảnh: thay lịch train và chọn best-validation làm AP50 validation thay đổi **{delta:+.2f} điểm phần trăm**. Chưa tách riêng tác dụng của số epoch và chọn checkpoint. Không dùng điểm test để chọn siêu tham số.','','## Số epoch thực tế','', '| Nhánh | Epoch đã chạy | Giới hạn |','|---|---:|---:|']
    for case,info in infos.items():lines.append(f"| {case} | {info['epochs_completed']} | {info['max_epochs']} |")
    lines+=['','## Cách đọc kết quả','','Few-shot là trung bình5 support trial; full205 chỉ một seed. SD và từng trial lưu trong JSON. Full205 có214 WBC box, khác ngân sách nhãn với few20 có20 box; không trộn hai nhánh để tuyên bố thắng few-shot. AP dùng COCO chung, score floor0,01/max50; TP/FP/FN dùng confidence0,25/IoU0,5 cố định.','','Test BCCD đã được xem ở chặng trước nên kết quả test cải tiến được ghi là exploratory follow-up, không là test mù mới. Các cấu hình/checkpoint đều được khóa bằng validation trước khi đọc kết quả follow-up. Không dùng các kết quả này để kết luận về classification DINOv2/LoRA hoặc nhận diện tế bào ác tính.','','## Kết luận thực hành','','Đối chiếu nhánh đủ dữ liệu để biết chất lượng có thể đạt với toàn bộ205 ảnh train; dùng nhánh few20 để đánh giá giới hạn khi chỉ có20 nhãn. Không kết luận chỉ cần tăng epoch là mọi mô hình đều tốt hơn. Không chuyển demo.','']
    (ROOT/'docs/IMPROVE23_STATUS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6));names=['20 ảnh, 15 epoch','20 ảnh, train lâu\nbest-validation','205 ảnh, train lâu\nbest-validation'];keys=list(labels)
    for ax,split,title in zip(axes,['val','test'],['Validation: chọn checkpoint','Test đã từng xem: đánh giá bổ sung']):
        x=np.arange(3)
        ax.bar(x-.18,[100*comparisons[split][k]['ap50']['mean'] for k in keys],width=.36,label='AP50')
        ax.bar(x+.18,[100*comparisons[split][k]['ap_50_95']['mean'] for k in keys],width=.36,label='AP50–95')
        ax.set(title=title,xticks=x,xticklabels=names,ylabel='AP (%)',ylim=(0,100));ax.legend();ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'output/figures/improve23_comparison.png',dpi=160);plt.close(fig)
    # Actual learning curves show plateau/early stopping rather than assuming 100 epochs ran.
    import csv
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for case,ax in [('full205',axes[0]),('few20_trial0',axes[1])]:
        with (OUT/case/'fit/results.csv').open() as stream:history=[{k.strip():v for k,v in r.items()} for r in csv.DictReader(stream)]
        for key,label in [('metrics/mAP50(B)','AP50'),('metrics/mAP50-95(B)','AP50–95')]:ax.plot([int(r['epoch']) for r in history],[100*float(r[key]) for r in history],label=label)
        ax.set(title=case+' — validation',xlabel='Epoch',ylabel='AP (%)',ylim=(0,100));ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'output/figures/improve23_learning_curves.png',dpi=160);plt.close(fig)
    checks=subprocess.run([sys.executable,'-m','unittest','tests.test_improve23','-v'],cwd=ROOT,capture_output=True,text=True)
    (OUT/'tests.log').write_text(checks.stdout+checks.stderr,encoding='utf-8')
    if checks.returncode:raise RuntimeError('Improvement artifact checks failed')
    print('YOLO improvement report and checks passed',flush=True)


if __name__=='__main__':main()
