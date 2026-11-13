"""Summarize the completed development milestone without using held-out test."""
import csv
import json
from pathlib import Path
import sys
import socket

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.analyze_errors import match_boxes
from scripts.run_smoke import save_json


def threshold_analysis(folder):
    data=json.loads((folder/'result.json').read_text())
    query=set(data['records'][0]['query_ids']);boxes={s:[] for s in query}
    with (ROOT/'data/manifests/bccd_boxes.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['sample_id'] in query:boxes[r['sample_id']].append([float(r[k]) for k in ['xmin','ymin','xmax','ymax']])
    records=[]
    for threshold in [.01,.1,.25,.5,.75,.9,.95]:
        tp=fp=fn=0
        for record in data['records']:
            for image in record['results']:
                predictions=[b+[s] for b,s in zip(image['boxes_xyxy'],image['scores']) if s>=threshold]
                matched,false,missed=match_boxes(predictions,boxes[image['sample_id']],.5)
                tp+=len(matched);fp+=len(false);fn+=len(missed)
        records.append({'confidence':threshold,'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'f1':2*tp/max(1,2*tp+fp+fn)})
    return {'sweep_aggregated_across_shots':records,'best_development_threshold':max(records,key=lambda r:r['f1']),'selection_scope':'validation_only_not_independent_evaluation; repeated_query_images_across_4_shots'}


def main():
    folder=ROOT/'runs/week21'
    classification=json.loads((folder/'classification/comparison.json').read_text())
    detection={name:json.loads((folder/name/'evaluation.json').read_text()) for name in ['devit','yolo_matched']}
    verification=json.loads((folder/'verification.json').read_text())
    memories={name:json.loads((folder/name/'memory_process.json').read_text()) for name in ['devit','yolo_matched']}
    threshold={name:threshold_analysis(folder/name) for name in ['devit','yolo_matched']}
    http=json.loads((folder/'demo_http.json').read_text()) if (folder/'demo_http.json').exists() else {'status':'not_run'}
    if http['status']!='passed':raise ValueError('HTTP demo checks must pass before reporting complete')
    data={'host':socket.gethostname(),'classification':classification,'detection':detection,'verification':verification,'demo_http':http,'process_memory':memories,'threshold_analysis':threshold,'test_used':False,'milestone':'21–27/11 development','detection_support_trials':1,'classification_support_trials':300}
    save_json(ROOT/'output/reports/week21_server.json',data)
    lines=['# Kết quả mốc 21–27/11','','Đã hoàn thành vòng phát triển: classification mở rộng 300 trial/phương pháp; detection 4 mức shot trên toàn bộ validation; demo ảnh đơn/ảnh nhiều tế bào với heatmap, và kiểm thử đầu ra. **Chưa dùng tập test hoặc AML để tuning/đánh giá mô hình trong mốc này.**','','## Classification — macro-F1 validation mean ± SD','','Cùng 300 trial support train, cùng 3.554 query, cùng 1/5/10/20-shot. Không chọn một trial cao điểm để đại diện cho mô hình.','','| Phương pháp | 1-shot | 5-shot | 10-shot | 20-shot |','|---|---:|---:|---:|---:|']
    labels={'baseline':'Baseline đóng băng','head_only':'Chỉ học classifier head','protonet':'ProtoNet learned projection','lora':'LoRA block cuối + head'}
    for name,label in labels.items():
        cells=[]
        for k in ['1','5','10','20']:
            v=classification['summary'][name][k]['macro_f1'];cells.append(f"{100*v['mean']:.2f}% ± {100*v['sd']:.2f}")
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines+=['','SD phản ánh support sampling, không là confidence interval bệnh nhân. Những cấu hình này chưa tuning search; ProtoNet học projection trên DINOv2 đóng băng, LoRA chỉ Q/V block cuối. 1-shot ProtoNet dùng hai view của cùng ảnh. Giữ head-only để tránh quy toàn bộ gain cho LoRA.','','## Detection — cùng target annotation budget và query','','Một support trial (trial 0), cùng K ảnh/box WBC từ BCCD train và toàn bộ 87 ảnh validation. Mỗi ảnh support có đúng một WBC box. Cả hai nhánh dùng pycocotools COCO bbox AP, score floor 0.01, max 50 detections/image. Khác external pretrained weights/RPN, không gọi là ngân sách pretraining bằng nhau.','','| Shot | DE-ViT AP50 | DE-ViT AP50–95 | YOLO K-shot AP50 | YOLO K-shot AP50–95 |','|---|---:|---:|---:|---:|']
    for a,b in zip(detection['devit']['results'],detection['yolo_matched']['results']):
        if a['shots_per_class']!=b['shots_per_class']:raise ValueError('Mismatched shots')
        lines.append(f"| {a['shots_per_class']} | {100*a['ap50']:.2f}% | {100*a['ap_50_95']:.2f}% | {100*b['ap50']:.2f}% | {100*b['ap_50_95']:.2f}% |")
    lines+=['','YOLO K-shot huấn luyện 15 epoch/shot với generic pretrained initialization, chọn best trên validation. DE-ViT không target fine-tune, thay prototype WBC từ support. YOLO full supervision 205 ảnh thuộc baseline khác, không trộn vào bảng ngân sách K-shot này. Một support trial và validation còn nhỏ: chưa kết luận ưu thế tổng quát hoặc kết quả final benchmark.','','## Lỗi và xử lý','','- Đã kiểm tra baseline parity trên đủ 1.200 episode, tính nhất quán của nhãn và support/query.','- Đã kiểm tra forward từ checkpoint LoRA/ProtoNet với ảnh thật khớp score của pipeline cache; heatmap có gradient hữu hạn, khác zero.','- Không sửa nhãn theo hình thái hoặc tự xóa ảnh gần giống theo dHash.','- Phân tích ngưỡng confidence chung trên validation để mô tả trade-off FP/FN; chưa dùng threshold chọn từ validation để gọi là kết quả độc lập.']
    for name in ['devit','yolo_matched']:
        best=threshold[name]['best_development_threshold'];lines.append(f"- {name}: ngưỡng phát triển tốt nhất trong grid = {best['confidence']}, F1 gộp bốn mức shot = {best['f1']:.3f}. Chi tiết sweep trong JSON; cùng ảnh query được lặp giữa các shot.")
    lines+=['','## Demo','','Mở tunnel từ máy bạn:','','```powershell','ssh -L 7860:127.0.0.1:7860 <runtime>','```','','Sau đó truy cập **http://localhost:7860**. Dịch vụ chỉ bind loopback trên server, không public. Nếu dịch vụ đã tắt:','','```bash','cd ','CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/serve_demo.py','```','','Demo dùng checkpoint trial 0, 20-shot đã định trước, không chọn trial có điểm cao. Có ảnh validation mẫu, upload ảnh, chọn classifier, chế độ cell/smear và heatmap absolute Input×Gradient của logit lớp dự đoán. Đây là độ nhạy của mô hình, không phải segmentation, bằng chứng nhân quả hoặc vùng tổn thương được xác nhận. Score chưa calibration. BCCD không có nhãn ung thư từng box nên chế độ smear chỉ chứng minh tích hợp.','','## Tài nguyên và bằng chứng','']
    lines.append(f"Peak reserved PyTorch classification: {classification['memory']['peak_reserved_gib']:.3f} GiB; allocator cap 16 GiB.")
    for name,m in memories.items():lines.append(f"- {name}: peak nvidia-smi riêng PID ghi nhận {m['peak_process_memory_mib']} MiB, {m['samples']} mẫu, vượt 20 GB: {m['limit_breached']}.")
    lines+=['','môi trường thực nghiệm đủ dung lượng trong lượt chạy này; chưa cần server dự phòng. Không đưa private key/token, raw data, feature cache hoặc weights lên Git. Các kết quả cũ giữ nguyên; kết quả mới ở `runs/week21/`.','','## Còn lại ở mốc sau','','Ablation màu/stain, calibration/hyperparameter selection có protocol rõ ràng, mở rộng detection nhiều support trial, sau đó khóa cấu hình để đánh giá test/cross-source. Đồ án chưa hoàn thành chỉ vì đã hoàn thành mốc triển khai này.','']
    lines+=['## Giới hạn kiểm tra giao diện','','Kiểm thử HTTP, inference, input lỗi và tính đúng của checkpoint/heatmap đã đạt. Computer Use dừng vì không xác định được URL Chrome đủ chắc chắn để kiểm tra chính sách, nên bố cục trình duyệt chưa được kiểm tra trực quan.','']
    (ROOT/'docs/WEEK21_STATUS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    for name,label in labels.items():
        v=[classification['summary'][name][str(k)]['macro_f1'] for k in [1,5,10,20]]
        ax.errorbar([1,5,10,20],[100*r['mean'] for r in v],yerr=[100*r['sd'] for r in v],marker='o',capsize=3,label=label)
    ax.set(xticks=[1,5,10,20],xlabel='Số ảnh có nhãn mỗi lớp',ylabel='Macro-F1 validation (%)',title='300 trial ghép cặp — trung bình ± SD');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(folder/'comparison_300.png',dpi=150);plt.close(fig)
    from PIL import Image
    from bloodcells.data import read_manifest
    row=read_manifest('data/splits/cnmc_val.csv')[0]
    fig,axes=plt.subplots(1,4,figsize=(12,3.8))
    with Image.open(ROOT/row['path']) as original:axes[0].imshow(original.convert('RGB'))
    axes[0].set_title('Ảnh validation gốc')
    for ax,method in zip(axes[1:],['baseline','protonet','lora']):
        with Image.open(folder/f'heatmap_{method}.png') as image:ax.imshow(image)
        ax.set_title({'baseline':'Baseline','protonet':'ProtoNet projection','lora':'LoRA + head'}[method])
    for ax in axes:ax.axis('off')
    fig.suptitle('Heatmap độ nhạy Input × Gradient · cùng một ảnh, trial 0, 20-shot',fontsize=12)
    fig.subplots_adjust(left=.02,right=.98,top=.8,bottom=.06,wspace=.12);fig.savefig(folder/'heatmap_comparison.png',dpi=150);plt.close(fig)
    print('Week21 report complete')


if __name__=='__main__':main()
