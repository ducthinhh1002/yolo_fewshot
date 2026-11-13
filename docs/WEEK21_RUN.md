# Mốc 21–27/11: mở rộng mô hình và demo

Thực hiện sớm theo yêu cầu ngày 01/11/2026. Các bước này là vòng phát triển trên **validation**, không phải đánh giá cuối trên test.

## Nơi chạy và tài nguyên


## Chạy lại

```bash
cd /path/to/yolo_fewshot
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/run_adaptation.py \
  --config configs/week21_classification.json --stage experiment
bash scripts/run_week21_detection.sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/report_week21.py
```

Yêu cầu đã có token cache `runs/adaptation_v1/`, feature DINOv2 `runs/baseline_v1/`, và môi trường `.venv-devit` theo `DEVIT_RUN.md`. Không dùng lại cache nếu thay raw images, manifest, preprocessing hoặc backbone revision. Script kiểm tra hash manifest và thứ tự sample ID.

File config smoke cũ đã bị xóa ở local trước lượt này; giữ nguyên thay đổi đó. Các lệnh mới nhận config tường minh, không khôi phục file cũ và không ghi đè các kết quả 30-trial trước đây.

### Classification

`configs/week21_classification.json`: giữ nguyên cấu hình thích nghi đã chạy 30 trial, mở rộng **300 trial × 4 mức shot × 4 phương pháp**, cùng 3.554 query C-NMC validation. Tái dùng prefix token cache đóng băng, không nhân bản 2.8 GB cache. Reset adapter/head/projection độc lập từng episode. Có kiểm thử baseline 1.200 episode khớp lần trước.

Giữ rõ định nghĩa: ProtoNet là learned residual projection episodic trên backbone đóng băng; LoRA rank 4 vào Q/V block cuối + head. 1-shot ProtoNet dùng hai view của cùng support ảnh, không có tế bào query train độc lập. Head-only là đối chứng, external labels đầy đủ không dùng để học metric.

### Detection

`configs/week21_detection.json`: trial 0, cùng 1/5/10/20 WBC instances từ canonical support, query toàn bộ 87 ảnh BCCD validation. DE-ViT không target fine-tune, dùng checkpoint tác giả + support prototype. YOLO K-shot khởi tạo generic pretrained độc lập từng mức, train 15 epoch/shot, đúng K target images/boxes, chọn checkpoint best trên validation. Cả hai output cùng định dạng box/score và pycocotools COCO AP, tối đa 50 detections/image, score floor 0.01.

Đây là **matched target annotation budget**, không phải matched external pretraining, compute hoặc backbone. Chưa mở rộng detection 300 support trial. Không đưa YOLO full-supervision 205 target images vào bảng K-shot để kết luận sai.

`monitor_remote_job.py` ghi bộ nhớ riêng PID qua nvidia-smi mỗi giây và dừng job nếu ghi nhận ≥20 GB. Kèm cap allocator 16 GiB cho mọi model runner; số peak PyTorch và peak nvidia-smi là hai đại lượng khác nhau. Không tính tổng bộ nhớ của những người dùng khác trên GPU chung.

## Demo

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/serve_demo.py
# Kiểm tra HTTP bằng terminal khác trên server:
.venv/bin/python scripts/test_demo_http.py
```

Từ máy bạn:

```powershell
```

Mở `http://localhost:7860`. Demo chỉ bind loopback trên server, không public. Có chọn ảnh đơn / ảnh nhiều tế bào, upload JPG/PNG/BMP, ví dụ validation và baseline/ProtoNet/LoRA (trial 0, 20-shot định trước, không chọn trial cao điểm).

Mỗi tế bào trả nhãn, abnormal score **chưa hiệu chuẩn**, và heatmap **absolute Input×Gradient của logit lớp dự đoán**. Heatmap loại phần padding và đặt lại đúng kích thước ảnh; không phải phân đoạn hoặc bằng chứng nhân quả. Mode smear dùng YOLO full-supervision để tìm tối đa 10 vùng rồi phân loại từng crop; do không có box+cancer ground truth, chỉ là demo tích hợp, không xác thực chẩn đoán.

Giới hạn upload 12 MB/16 megapixel; server giảm cạnh ảnh xuống tối đa 1600, xử lý lần lượt một request GPU để không nhân bộ nhớ. Không lưu ảnh upload xuống raw data.

`verify_week21.py` kiểm tra prediction từ model đầy đủ khớp scores từ token cache (trial 0, 20-shot), heatmap không NaN/zero, và mode smear. `test_demo_http.py` kiểm tra tất cả classifier, ví dụ cell/smear và lỗi input HTTP.

## Đầu ra

Server: `runs/week21/classification/`, `devit/`, `yolo_matched/`, `verification.json`, `demo_http.json` và các `*_memory.json`. LoRA/ProtoNet checkpoint trial 0, raw scores và các ảnh heatmap giữ trên server. Báo cáo nhẹ: `docs/WEEK21_STATUS.md`, `output/reports/week21_server.json` và `output/figures/week21_*.png`.

Các mốc sau vẫn còn: ablation stain/color, calibration và chọn hyperparameter có kế hoạch; detection nhiều support trial; khóa config rồi mới test/cross-source; hoàn thiện báo cáo và đánh giá giới hạn.
