# Chặng tuần tiếp theo: đánh giá detection test và tổng hợp thực nghiệm

Theo yêu cầu, bỏ phần chuyển demo. Chạy trên môi trường thực nghiệm, thư mục ``, GPU vật lý1; không dùng GPU môi trường thực nghiệm hoặc GPU local. Tiếp nối classification final test/cross-source đã hoàn thành.

| Ngày trong chặng | Công việc | Đầu ra |
|---|---|---|
| 1 | Dựng môi trường DE-ViT, tải checkpoint chính thức, khóa protocol | Hash model/code/split/support trước inference test |
| 2–4 | Chạy YOLO và DE-ViT 1/5/10/20-shot qua 5 bộ support ghép cặp | 40 cấu hình, cùng72 query test và71 WBC box |
| 5 | Tổng hợp AP50/AP50–95, TP/FP/FN ở ngưỡng cố định | Mean/SD theo support, không coi query lặp là độc lập |
| 6 | Kiểm tra ngân sách nhãn, checkpoint, bộ nhớ, ảnh lỗi | Kiểm thử artifact và hình minh họa dự đoán thật |
| 7 | Kết hợp với classification, viết phân tích/giới hạn | Kết luận có căn cứ cho phần thực nghiệm báo cáo |

Các bước được chạy ngay theo yêu cầu, không phải chờ đủ từng ngày. Mục tiêu tuần này là đánh giá mô hình đã chốt và hoàn thiện bằng chứng; không tiếp tục tối ưu trên test.

## Protocol

`configs/detection23.json`: support trial0–4 từ danh sách canonical, K ảnh mỗi ảnh đúng1 WBC box; cả hai phương pháp dùng cùng support IDs/query IDs. Query là toàn bộ BCCD test72 ảnh,71 box. Giữ15 epoch YOLO và checkpoint cuối, tắt validation giữa epoch; không chọn best bằng test. DE-ViT giữ official learned parameters, reference COCO prototypes và RPN; chỉ thay WBC prototype. Source pinnedcommit `9cab390fbe78b3bc8d62c224411dce1c71056cf9`, compatibility patch API không đổi kiến trúc.

Giữ score floor0,01 và tối đa50 output/ảnh cho hai nhánh; pycocotoolsCOCO AP chung. Chẩn đoán TP/FP/FN confidence0,25 IoU0,5 đã cố định trước test. Không quét ngưỡng để chọn kết quả đẹp trên test. Khác pretraining/kiến trúc/compute nên chỉ nói cùng ngân sách nhãn đích.

Môi trường `.venv23` cho YOLO, `.venv-devit23` riêng DE-ViT; CPU-only auxiliary Detectron extension, CUDA ROIAlign/NMS do TorchVision. GPU process `VLLM:Engine`, allocator cap16GiB, monitor riêng PID và ngắt ở20GB.

```bash
cd /path/to/yolo_fewshot
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 .venv23/bin/python scripts/run_detection23.py
```

Resume theo artifact hoàn thành, phải giữ nguyên hash model/code/config/data trong `runs/detection23/protocol.lock.json`. Kết quả ở `runs/detection23/`; báo cáo nhẹ `docs/DETECTION23_STATUS.md`, `output/reports/detection23_server.json`, hình `output/figures/detection23_*.png`.

Chỉ chạy5 support trial thay vì toàn bộ300 detection canonical; SD là mô tả support sampling. BCCD không có patient IDs hoặc box cancer label. Không tuyên bố chia độc lập bệnh nhân hoặc phát hiện ung thư từ benchmark này. Ảnh minh họa lỗi lấy trial0/20-shot, chọn tổngFP+FN cao để giải thích lỗi, không đại diện kết quả trung bình. Kết quả phân loại nằm trong `docs/FINAL23_STATUS.md`; không trộn macro-F1 với AP thành một điểm chung.
