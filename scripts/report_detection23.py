"""Report frozen BCCD test results and actual error examples, no test tuning."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bloodcells.data import read_manifest
from scripts.analyze_errors import match_boxes
from scripts.run_smoke import save_json
OUT=ROOT/'runs/detection23'


def main():
    config=json.loads((ROOT/'configs/detection23.json').read_text())
    query=read_manifest('data/splits/bccd_test.csv');ids=[r['sample_id'] for r in query];records=[];memory=[];examples={}
    for trial in config['trials']:
        pair={}
        for method in ['devit','yolo_matched']:
            folder=OUT/f'trial{trial}/{method}';result=json.loads((folder/'result.json').read_text());evaluation=json.loads((folder/'evaluation.json').read_text());m=json.loads((folder/'memory_process.json').read_text())
            assert result['status']=='passed' and result['test_used']
            assert evaluation['query_split']=='bccd_test' and evaluation['images']==72 and evaluation['ground_truth_wbc_boxes']==71
            assert m['returncode']==0 and not m['limit_breached'] and m['samples']>0
            memory.append({'trial':trial,'method':method,**m})
            if method=='devit':assert result['missing_learned_parameters']==[]
            else:assert result['config']['yolo_checkpoint']=='last' and not result['config']['yolo_val_during_training']
            pair[method]={r['shots_per_class']:r for r in result['records']}
            for r in result['records']:
                assert r['query_ids']==ids and len(set(r['support_ids']))==r['shots_per_class']
                assert not set(r['support_ids'])&set(ids)
                for image in r['results']:
                    assert len(image['boxes_xyxy'])==len(image['scores'])
                    assert np.isfinite(np.array(image['boxes_xyxy'])).all()
                    assert all(0<=score<=1 for score in image['scores'])
                if trial==0 and r['shots_per_class']==20:examples[method]=r
            for r in evaluation['results']:records.append({'trial':trial,'method':method,**r})
        for k in config['shots']:assert pair['devit'][k]['support_ids']==pair['yolo_matched'][k]['support_ids']
    summary=[]
    metrics=['ap50','ap_50_95','tp_conf025_iou05','fp_conf025_iou05','fn_conf025_iou05']
    for method in ['devit','yolo_matched']:
        for k in config['shots']:
            group=[r for r in records if r['method']==method and r['shots_per_class']==k]
            assert len(group)==5
            summary.append({'method':method,'shots_per_class':k,**{metric:{'mean':float(np.mean([r[metric] for r in group])),'sd':float(np.std([r[metric] for r in group],ddof=1))} for metric in metrics}})
    data={'status':'passed','query':'bccd_test','images':72,'wbc_boxes':71,'support_trials':5,'summary':summary,'per_trial':records,'memory':memory,'test_used':True,'test_tuning':False,'demo_migration':False,'protocol':json.loads((OUT/'protocol.lock.json').read_text()),'limitations':['Five support trials, not all 300 canonical trials. SD reflects support sampling on repeated query images; not a patient CI.','BCCD lacks patient IDs; no patient-disjoint or clinical cancer-detection claim.','Matched target annotations, not matched pretraining/architecture/compute.','YOLO fixed epoch15; no checkpoint/threshold/HP selection on test.']}
    save_json(ROOT/'output/reports/detection23_server.json',data)
    lines=['# Chặng tiếp: detection trên BCCD test','','Chạy trên môi trường thực nghiệm GPU1. Cấu hình đã khóa trước inference test; cùng 5 bộ support train (trial0–4), mỗi K ảnh chứa đúng K WBC box. Query cố định 72 ảnh test, 71 WBC box. Không chuyển demo theo yêu cầu.','','| Phương pháp | Shot | AP50 mean ± SD (%) | AP50–95 mean ± SD (%) |','|---|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['method']} | {r['shots_per_class']} | {100*r['ap50']['mean']:.2f} ± {100*r['ap50']['sd']:.2f} | {100*r['ap_50_95']['mean']:.2f} ± {100*r['ap_50_95']['sd']:.2f} |")
    lines+=['','## Lỗi ở 20-shot','','Trung bình TP/FP/FN trên mỗi trial, ngưỡng confidence0,25 và IoU0,5 cố định trước test.','','| Phương pháp | TP | FP | FN |','|---|---:|---:|---:|']
    for r in summary:
        if r['shots_per_class']==20:lines.append(f"| {r['method']} | {r['tp_conf025_iou05']['mean']:.1f} | {r['fp_conf025_iou05']['mean']:.1f} | {r['fn_conf025_iou05']['mean']:.1f} |")
    lines+=['','## Giao thức và giới hạn','','YOLO khởi tạo generic YOLO11n, huấn luyện đúng K support ảnh, lấy checkpoint cuối epoch15. Validation trong quá trình train tắt; Ultralytics có thể tính validation cuối nhưng không dùng để chọn checkpoint. Test chỉ dùng sau huấn luyện. DE-ViT dùng đầy đủ learned parameters từ checkpoint tác giả và thay prototype WBC, giữ 80 reference classes để thực hiện đúng model. Khác pretraining và kiến trúc nên chỉ ghép cặp ngân sách nhãn đích.','','Chạy 5 support trial, chưa chạy toàn bộ300 trial detection. SD phản ánh đổi support, không là CI bệnh nhân; BCCD không có patient mapping và không có nhãn ung thư mỗi box. Các query ảnh lặp giữa trial không là mẫu độc lập. Không chọn lại ngưỡng hoặc siêu tham số bằng test.','','## Đầu ra và bước tiếp theo','','Báo cáo JSON có từng trial, số lỗi, hash model/code/data và bộ nhớ riêng process. Hình lỗi lấy trial0, 20-shot; chọn theo tổng FP+FN để minh họa lỗi nặng, không đại diện độ chính xác trung bình.','','Đã có classification test/cross-source và detection test để tổng hợp phần kết quả. Bước kế tiếp là viết phân tích so sánh, giới hạn và kết luận đồ án, hoàn thiện báo cáo; không tiếp tục tuning trên test. Không chuyển demo.','']
    (ROOT/'docs/DETECTION23_STATUS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    (ROOT/'output/figures').mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for method in ['devit','yolo_matched']:
        group=[r for r in summary if r['method']==method]
        for ax,metric,title in zip(axes,['ap50','ap_50_95'],['AP50','AP50–95']):
            ax.errorbar(config['shots'],[100*r[metric]['mean'] for r in group],yerr=[100*r[metric]['sd'] for r in group],capsize=3,marker='o',label=method)
            ax.set(title=title+' — BCCD test, 5 bộ support',xlabel='Số ảnh support',ylabel='AP (%)',xticks=config['shots'],ylim=(0,100));ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(ROOT/'output/figures/detection23_comparison.png',dpi=160);plt.close(fig)
    boxes={s:[] for s in ids}
    with (ROOT/'data/manifests/bccd_boxes.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['sample_id'] in boxes:boxes[r['sample_id']].append([float(r[k]) for k in ['xmin','ymin','xmax','ymax']])
    lookup={r['sample_id']:r for r in query};errors=[];fig,axes=plt.subplots(2,3,figsize=(13,9.5))
    for row,(method,record) in enumerate(examples.items()):
        cases=[]
        for image in record['results']:
            predictions=[b+[s] for b,s in zip(image['boxes_xyxy'],image['scores']) if s>=.25]
            tp,fp,fn=match_boxes(predictions,boxes[image['sample_id']],.5)
            cases.append((len(fp)+len(fn),image['sample_id'],predictions,len(tp),len(fp),len(fn)))
        for ax,case in zip(axes[row],sorted(cases,key=lambda x:(-x[0],x[1]))[:3]):
            _,sample,predictions,tp,fp,fn=case
            with Image.open(ROOT/lookup[sample]['path']) as image:ax.imshow(image.convert('RGB'))
            for b in boxes[sample]:ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='lime',linewidth=2))
            for b in predictions:ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='red',linewidth=1,alpha=.7))
            ax.set_title(f'{method}: TP={tp}, FP={fp}, FN={fn}\n{sample}',fontsize=9);ax.axis('off')
            errors.append({'method':method,'sample_id':sample,'tp':tp,'fp':fp,'fn':fn})
    fig.suptitle('Ví dụ lỗi nặng — trial0, 20-shot; xanh: nhãn thật, đỏ: dự đoán (confidence ≥0,25)',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94),h_pad=4,w_pad=.8);fig.savefig(ROOT/'output/figures/detection23_errors.png',dpi=160);plt.close(fig)
    save_json(OUT/'error_examples.json',errors)
    classification_path=ROOT/'output/reports/final23_server.json'
    if classification_path.exists():
        classification=json.loads(classification_path.read_text())
        combined=['# Tổng hợp kết quả thực nghiệm','','## Phân loại tế bào — 300 support trial','','Macro-F1 trung bình ± SD; cùng support/query giữa baseline, head-only, ProtoNet và LoRA. Ngưỡng0,5 và cấu hình khóa trước test.','','| Tập, 20-shot | Baseline | Head-only | ProtoNet | LoRA |','|---|---:|---:|---:|---:|']
        for dataset in ['cnmc','aml']:
            group={r['method']:r['macro_f1'] for r in classification['summary'] if r['dataset']==dataset and r['shots_per_class']==20}
            combined.append('| '+dataset+' | '+' | '.join(f"{100*group[m]['mean']:.2f} ± {100*group[m]['sd']:.2f}%" for m in ['baseline','head_only','protonet','lora'])+' |')
        combined+=['','Trên C-NMC test, LoRA và head-only có điểm trung bình gần nhau; chưa có bằng chứng lợi ích rõ ràng riêng của adapter so với học head. ProtoNet/LoRA vẫn bị giới hạn khi đổi sang AML; AML thay cả nguồn và dòng bệnh nên không diễn giải như external validation cùng bệnh. Không chọn lại siêu tham số bằng các kết quả này.','','## Phát hiện WBC — 5 support trial','','| Phương pháp, 20-shot | AP50 | AP50–95 | FP/72 ảnh, conf0,25 | FN/71 box, conf0,25 |','|---|---:|---:|---:|---:|']
        for r in summary:
            if r['shots_per_class']==20:combined.append(f"| {r['method']} | {100*r['ap50']['mean']:.2f} ± {100*r['ap50']['sd']:.2f}% | {100*r['ap_50_95']['mean']:.2f} ± {100*r['ap_50_95']['sd']:.2f}% | {r['fp_conf025_iou05']['mean']:.1f} | {r['fn_conf025_iou05']['mean']:.1f} |")
        combined+=['','AP và TP/FP/FN đo các mặt khác nhau, không dùng một chỉ số để bỏ qua các lỗi còn lại. Cùng ngân sách nhãn đích nhưng khác pretraining/kiến trúc. Detection chỉ có5 bộ support; cần ghi rõ hạn chế này thay vì gọi là300-trial benchmark.','','## Giới hạn chung','','C-NMC có patient-disjoint split; bootstrap bệnh nhân chỉ báo cáo điều kiện theo trial0. BCCD/AML thiếu mapping bệnh nhân nên không có CI bệnh nhân đáng tin cậy. SD giữa trial là dao động theo support trên cùng query, không là CI trên các bệnh nhân độc lập. BCCD đánh giá WBC, không phải cancer detection. Chế độ ghép detection/classification không có cancer ground truth từng box để đánh giá end-to-end.','','Đối chứng màu và calibration tuần trước là kết quả development riêng. Primary final comparison dùng RGB gốc và ngưỡng0,5; không cộng các mức tăng từ các cấu hình khác nhau.','','## Công việc tiếp theo','','Hoàn thiện chương phương pháp, kết quả, phân tích lỗi và giới hạn; chọn hình minh họa từ artifact thực, ghi rõ giao thức và ngân sách nhãn. Rà soát trích dẫn/provenance và tính tái lập trước hạn30/12. Nếu thêm cấu hình mô hình, phải ghi là exploratory và dùng protocol đánh giá mới; không tiếp tục tối ưu để tăng điểm trên test đã xem. Theo yêu cầu, không chuyển demo.','']
        (ROOT/'docs/EXPERIMENT_SUMMARY.md').write_text('\n'.join(combined),encoding='utf-8')
    checked=subprocess.run([sys.executable,'-m','unittest','tests.test_detection23','tests.test_adaptation_outputs.DetectionMatching','-v'],cwd=ROOT,capture_output=True,text=True)
    (OUT/'tests.log').write_text(checked.stdout+checked.stderr,encoding='utf-8')
    if checked.returncode:raise RuntimeError('Detection23 checks failed: see tests.log')
    print('Detection23 report, figures and tests passed',flush=True)


if __name__=='__main__':main()
