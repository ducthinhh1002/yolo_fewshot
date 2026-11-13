"""Report all planned development outcomes, including unsuccessful changes."""
import json
import hashlib
from collections import Counter
from pathlib import Path
import sys
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_smoke import save_json
from bloodcells.data import read_manifest


def main():
    out=ROOT/'runs/week28'
    calibration=json.loads((out/'calibration.json').read_text())
    color=json.loads((out/'color.json').read_text())
    partition=json.loads((out/'development_partition.json').read_text())
    val=read_manifest('data/splits/cnmc_val.csv')
    group_counts={phase:dict(Counter(r['label'] for r in val if r['sample_id'] in set(partition[phase+'_sample_ids']))) for phase in ['selection','evaluation']}
    detection=[];memories=[]
    for trial in range(5):
        records={}
        for method in ['devit','yolo_matched']:
            folder=(ROOT/'runs/week21'/method if trial==0 else out/f'detection/trial{trial}/{method}') if method=='devit' else out/f'detection_final15/trial{trial}/{method}'
            artifact=json.loads((folder/'result.json').read_text())
            evaluation=json.loads((folder/'evaluation.json').read_text())
            assert artifact['status']=='passed' and not artifact['test_used']
            if method=='yolo_matched':
                assert artifact['config']['yolo_checkpoint']=='last' and artifact['config']['yolo_val_during_training'] is False
            assert evaluation['images']==87 and evaluation['ground_truth_wbc_boxes']==87
            records[method]={r['shots_per_class']:r for r in artifact['records']}
            memory=json.loads((folder/'memory_process.json').read_text())
            assert memory['samples']>0 and not memory['limit_breached']
            memories.append({'trial':trial,'method':method,**memory})
            for r in evaluation['results']:detection.append({'trial':trial,'method':method,**r})
        for k in [1,5,10,20]:
            a,b=records['devit'][k],records['yolo_matched'][k]
            assert a['support_ids']==b['support_ids'] and a['query_ids']==b['query_ids']
            assert len(a['support_ids'])==k
    summary=[]
    for method in ['devit','yolo_matched']:
        for k in [1,5,10,20]:
            group=[r for r in detection if r['method']==method and r['shots_per_class']==k]
            assert len(group)==5
            summary.append({'method':method,'shots_per_class':k,**{metric:{'mean':float(np.mean([r[metric] for r in group])),'sd':float(np.std([r[metric] for r in group],ddof=1))} for metric in ['ap50','ap_50_95','tp_conf025_iou05','fp_conf025_iou05','fn_conf025_iou05']}})
    sources=['scripts/run_week28.py','scripts/run_week28_quality.py','scripts/run_matched_yolo.py','scripts/run_devit_smoke.py','scripts/evaluate_devit_smoke.py','configs/week21_classification.json','configs/week21_detection.json','data/splits/cnmc_train.csv','data/splits/cnmc_val.csv','data/splits/bccd_train.csv','data/splits/bccd_val.csv','data/episodes/classification.jsonl','data/episodes/detection.jsonl']
    provenance={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    data={'calibration':calibration,'color':color,'development_class_counts':group_counts,'detection_trials':detection,'detection_summary':summary,'memory':memories,'provenance_sha256':provenance,'test_used':False,'status':'passed','scope':'28/11–04/12 development milestone, executed early. Validation previously inspected; no final-test or clinical generalization claim.'}
    save_json(ROOT/'output/reports/week28_server.json',data)
    lines=['# Kết quả mốc 28/11–04/12','','Mục tiêu: kiểm chứng chất lượng và độ ổn định; không mặc định mọi thay đổi đều tăng điểm. Thực hiện sớm theo yêu cầu ngày 03/11/2026, chỉ dùng train/validation.','','## Calibration và ngưỡng quyết định','','Chọn temperature/ngưỡng bằng 50 support trial đầu và nhóm bệnh nhân selection. Báo cáo trên 250 trial còn lại và nhóm bệnh nhân validation khác. Hai nhóm đã từng thuộc validation được xem ở mốc trước; đây là kiểm tra phát triển, không phải test độc lập. Temperature không đổi nhãn tại ngưỡng 0,5.','','| Phương pháp, 20-shot | Macro-F1 gốc | Sau chọn ngưỡng | Brier gốc → hiệu chỉnh |','|---|---:|---:|---:|']
    for r in calibration['records']:
        if r['shots_per_class']==20:lines.append(f"| {r['method']} | {100*r['raw']['macro_f1_mean']:.2f}% | {100*r['selected_threshold']['macro_f1_mean']:.2f}% | {r['raw']['brier']:.4f} → {r['temperature_only']['brier']:.4f} |")
    regressions=[r['method'] for r in calibration['records'] if r['shots_per_class']==20 and r['selected_threshold']['macro_f1_mean']<r['raw']['macro_f1_mean']]
    lines+=['',f"Ngưỡng chọn từ selection làm giảm macro-F1 evaluation ở 20-shot cho: {', '.join(regressions) if regressions else 'không có phương pháp nào'}. Không tự áp dụng ngưỡng mới cho tất cả mô hình. Brier thấp hơn thể hiện sai số bình phương của điểm dự đoán thấp hơn; không đồng nghĩa nhãn phân loại chính xác hơn."]
    lines+=['','Không so trực tiếp điểm trên nhóm evaluation 1.021 ảnh với điểm tuần trước trên toàn bộ 3.554 ảnh. Temperature tìm trong grid 0,05–20; giá trị nằm ở biên grid chưa chứng minh là tối ưu. Không mở rộng grid sau khi xem evaluation.','','## Đối chứng màu trên baseline DINOv2 đóng băng','','Ảnh gốc, ảnh xám và gray-world trên foreground (bỏ nền đen). Đây là thử nghiệm màu đơn giản, chưa phải chuẩn hóa stain chuyên biệt. Mỗi chế độ có 300 support trial; giữ cùng phân hoạch bệnh nhân/trial selection/evaluation như trên.','','| Chế độ, 20-shot | Macro-F1 selection | Macro-F1 evaluation |','|---|---:|---:|---:|']
    for r in color['records']:
        if r['shots_per_class']==20:lines.append(f"| {r['mode']} | {100*r['selection']['mean']:.2f}% | {100*r['evaluation']['mean']:.2f}% |")
    original=next(r for r in color['records'] if r['mode']=='original' and r['shots_per_class']==20)
    selected=next(r for r in color['records'] if r['mode']==color['selected_mode_per_shot']['20'] and r['shots_per_class']==20)
    lines+=['',f"Chế độ được chọn bằng selection thay đổi macro-F1 evaluation 20-shot {100*(selected['evaluation']['mean']-original['evaluation']['mean']):+.2f} điểm phần trăm so với ảnh gốc. Mức chênh lệch nhỏ; chưa có CI theo bệnh nhân hoặc kiểm định ý nghĩa thống kê. Không cộng mức tăng này với kết quả chọn ngưỡng vì chưa chạy cấu hình kết hợp."]
    lines+=['',f"Chế độ được chọn tại 20-shot bằng selection: **{color['selected_mode_per_shot']['20']}**.",'','## Detection: 5 bộ support ghép cặp','','Cùng 87 query validation, K ảnh có đúng K WBC box, trial 0–4. DE-ViT tái dùng trial0 tuần trước. YOLO chạy mới cả 5 trial, lấy checkpoint cuối epoch15; không chọn best trên validation. Tắt validation giữa các epoch để giảm overhead, vẫn đánh giá cuối và bằng COCO chung. Lượt trial1 chọn best-validation chạy dở đã dừng và loại khỏi báo cáo. Không trộn kết quả YOLO tuần trước vào mean/SD mới. SD phản ánh support sampling, không là CI bệnh nhân. Khác pretraining/kiến trúc; query vẫn là validation đã từng xem.','','| Phương pháp | Shot | AP50 trung bình ± SD | AP50–95 trung bình ± SD |','|---|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['method']} | {r['shots_per_class']} | {100*r['ap50']['mean']:.2f} ± {100*r['ap50']['sd']:.2f}% | {100*r['ap_50_95']['mean']:.2f} ± {100*r['ap_50_95']['sd']:.2f}% |")
    lines+=['','### Phát hiện nhầm và bỏ sót ở 20-shot','','Trung bình số TP/FP/FN trên 87 ảnh mỗi trial, confidence 0,25 và IoU 0,5 cố định; không chọn ngưỡng để tối ưu bảng này.','','| Phương pháp | TP | FP | FN |','|---|---:|---:|---:|']
    for r in summary:
        if r['shots_per_class']==20:lines.append(f"| {r['method']} | {r['tp_conf025_iou05']['mean']:.1f} | {r['fp_conf025_iou05']['mean']:.1f} | {r['fn_conf025_iou05']['mean']:.1f} |")
    lines+=['','## Giới hạn và bước tiếp theo','',f"Phân hoạch theo bệnh nhân nên tỷ lệ lớp theo ảnh vẫn khác: selection {group_counts['selection']}, evaluation {group_counts['evaluation']} (0: hem, 1: all). Có 8 bệnh nhân selection và 6 evaluation. Tập bệnh nhân nhỏ và tỷ lệ lớp khác có thể ảnh hưởng tính chuyển giao của ngưỡng; chưa có kiểm định nguyên nhân hoặc CI bệnh nhân trong mốc này.",'','Chưa tuning rank/LR LoRA hoặc chuẩn hóa stain chuyên biệt. Chưa tự đưa thay đổi vào demo hoặc chốt mô hình chỉ vì tăng điểm trên một nhóm validation. Xem kết quả selection/evaluation, ưu tiên cấu hình ổn định, đóng băng cấu hình và protocol trước khi đánh giá test/cross-source. AML có khác cả nguồn và dòng bệnh, phải báo cáo như stress test. Không có bảo đảm đạt một mức tăng điểm cố định.','']
    (ROOT/'docs/WEEK28_STATUS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(17,4.8))
    for method in ['devit','yolo_matched']:
        group=[r for r in summary if r['method']==method]
        axes[0].errorbar([r['shots_per_class'] for r in group],[100*r['ap50']['mean'] for r in group],yerr=[100*r['ap50']['sd'] for r in group],marker='o',capsize=3,label=method)
    axes[0].set(title='Detection: 5 bộ support — trung bình ± SD',xlabel='Số ảnh support',ylabel='AP50 validation (%)',xticks=[1,5,10,20]);axes[0].legend()
    for mode,label in [('original','Ảnh gốc'),('grayscale','Ảnh xám'),('gray_world_foreground','Gray-world foreground')]:
        group=[r for r in color['records'] if r['mode']==mode]
        axes[1].plot([r['shots_per_class'] for r in group],[100*r['evaluation']['mean'] for r in group],marker='o',label=label)
    axes[1].set(title='Đối chứng màu — nhóm evaluation phát triển',xlabel='Số ảnh support mỗi lớp',ylabel='Macro-F1 (%)',xticks=[1,5,10,20]);axes[1].legend(fontsize=8)
    calibrated=[r for r in calibration['records'] if r['shots_per_class']==20]
    x=np.arange(len(calibrated))
    axes[2].bar(x-.18,[100*r['raw']['macro_f1_mean'] for r in calibrated],width=.36,label='Ngưỡng gốc 0,5')
    axes[2].bar(x+.18,[100*r['selected_threshold']['macro_f1_mean'] for r in calibrated],width=.36,label='Ngưỡng chọn trên selection')
    axes[2].set(title='20-shot: ngưỡng có chuyển giao tốt không?',ylabel='Macro-F1 evaluation (%)',xticks=x,xticklabels=['Baseline','Head-only','ProtoNet','LoRA'],ylim=(0,100));axes[2].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'output/figures/week28_quality.png',dpi=160);plt.close(fig)
    checked=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,capture_output=True,text=True)
    (out/'tests.log').write_text(checked.stdout+checked.stderr,encoding='utf-8')
    save_json(out/'test_summary.json',{'status':'passed' if checked.returncode==0 else 'failed','returncode':checked.returncode,'log':'runs/week28/tests.log'})
    if checked.returncode:
        data['status']='failed';save_json(ROOT/'output/reports/week28_server.json',data)
        raise RuntimeError('Week28 checks failed; see runs/week28/tests.log')
    with (ROOT/'docs/WEEK28_STATUS.md').open('a',encoding='utf-8') as stream:
        stream.write('\nToàn bộ unittest trên server đã đạt; log: `runs/week28/tests.log`.\n')
    print('Week28 report, figures and full test suite verified and saved',flush=True)


if __name__=='__main__':main()
