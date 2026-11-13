# Cải thiện chất lượng detection trên .23

Người dùng yêu cầu cải thiện sau bảng few-shot test. Bảng đó chỉ dùng1/5/10/20 support ảnh và15 epoch, không phải train đủ205 ảnh. Chặng này ưu tiên detection YOLO; không hàm ý đã cải thiện classification DINOv2/ProtoNet/LoRA.

Hai nhánh giữ riêng ngân sách nhãn:

- Full supervision:205 ảnh train,214 WBC box,87 ảnh validation, YOLO11n generic pretrained, tối đa100 epoch, patience20, batch8.
- Few-shot20:5 support trial canonical, đúng20 ảnh/20 box mỗi trial, tối đa100 epoch, patience20, batch4. So với đúng checkpoint cuối epoch15 cũ trên cùng query validation.

Cả hai dùng640px, max50 output/ảnh; chọn best checkpoint bằng fitness validation. Early stopping có thể kết thúc trước100 epoch, phải báo cáo số epoch thực tế. Mặc định optimizer/augmentation của Ultralytics8.4.192 được giữ; khi đổi tổng epoch, lịch learning-rate/mosaic cũng thay đổi, nên không quy mọi chênh lệch riêng cho số epoch. Thay đổi còn bao gồm best-validation so với checkpoint cuối15.

Khóa checkpoint của cả6 model trước khi chạy đánh giá bổ sung trên72 ảnh/71 box BCCD test. Test đã được xem nên kết quả follow-up là exploratory, không phải test mù mới. Không chọn hyperparameter hoặc threshold theo test. Báo cáo AP COCO chung ởscore floor0,01 và chẩn đoán TP/FP/FN confidence0,25 IoU0,5.

```bash
cd /path/to/yolo_fewshot
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 .venv23/bin/python scripts/run_improve23.py
```

Hash train/config/code trong `runs/improve23/development.lock.json`; checkpoint đã chọn trong `selection.lock.json`. GPU process `VLLM:Engine`, cap16GiB/monitor20GB, chạy tuần tự trên môi trường thực nghiệm. Không chạy GPU local/môi trường thực nghiệm, không chuyển demo. Kết quả cũ giữ nguyên. Đầu ra mới: `docs/IMPROVE23_STATUS.md`, `output/reports/improve23_server.json`, `output/figures/improve23_*.png`.

Tham khảo tham số epochs/patience/checkpoint: [Ultralytics Train](https://docs.ultralytics.com/modes/train/). Bản cài thực nghiệm được giữ8.4.192, không nâng model theo phiên bản ví dụ mới trên website.
