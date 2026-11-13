# Kế hoạch 28/11–04/12: chất lượng và độ ổn định

Thực hiện sớm theo yêu cầu ngày 03/11/2026. Mục tiêu là đo được tác dụng của thay đổi và phát hiện giới hạn; không bảo đảm điểm tăng. Chạy GPU trên môi trường thực nghiệm, không chạy trên máy local. Server dự phòng chỉ dùng nếu môi trường thực nghiệm thiếu chỗ.

1. Tách lại C-NMC validation theo bệnh nhân, phân tầng lớp, deterministic SHA256; first50 support trial chọn cấu hình, other250 trial đánh giá trên bệnh nhân khác. Cả hai phần đã được xem ở các mốc trước nên chỉ gọi là development evaluation.
2. Fit temperature (NLL) và threshold (macro-F1) riêng cho từng phương pháp/mức shot trên phần selection. Báo cáo raw, temperature-only, selected-threshold; không chọn lại trên evaluation.
3. DINOv2 frozen cosine prototype: so sánh ảnh gốc, grayscale, gray-world foreground ở 1/5/10/20-shot. Phép đổi màu per-image deterministic, giữ nền đen; không dùng nhãn query hay mẫu stain từ test. Không gọi gray-world là chuẩn hóa stain chuyên biệt.
4. Detection: DE-ViT thêm trial 1–4, tái dùng trial0. YOLO chạy mới trial0–4, cùng K ảnh/box support và cùng 87 query. Giữ 15 epoch nhưng lấy checkpoint cuối epoch15, tắt validation giữa các epoch; không chọn best-validation. Thay đổi này giảm overhead và loại việc chọn checkpoint bằng query. Lượt trial1 best-validation chạy dở bị dừng và loại khỏi báo cáo. Không trộn YOLO best-validation tuần trước vào bảng mới. Báo cáo mean/SD qua 5 trial; không coi query lặp là độc lập.
5. Kiểm tra phân hoạch, phép biến đổi, support/query khớp, tài nguyên; lưu báo cáo và biểu đồ. Chưa sửa demo tự động hoặc chạy test/AML.

## Phân bổ công việc trong tuần

| Ngày theo mốc kế hoạch | Công việc | Đầu ra cần có |
|---|---|---|
| 28/11 | Khóa phân hoạch development theo bệnh nhân và support trial | Danh sách selection/evaluation tái lập được |
| 29/11 | Temperature và ngưỡng quyết định | So sánh F1, Brier, NLL trước/sau trên nhóm evaluation |
| 30/11–01/12 | Đối chứng màu và detection nhiều support | 3 chế độ ảnh; tổng 5 trial detection/phương pháp |
| 02/12 | Tổng hợp độ ổn định và lỗi còn lại | Bảng mean/SD, xác nhận ngân sách nhãn ghép cặp |
| 03/12 | Kiểm tra tái lập, giới hạn VRAM và biểu đồ | Kiểm thử đạt; báo cáo cả thay đổi không hiệu quả |
| 04/12 | Rà soát cấu hình ứng viên, chuẩn bị protocol test | Quyết định dựa trên selection; chưa chọn theo test |

Các bước được chạy sớm và tuần tự trên server theo yêu cầu, không phải đợi đến ngày trong bảng. Không so trực tiếp điểm trên nhóm evaluation 1.021 ảnh với điểm trên toàn bộ validation 3.554 ảnh để kết luận tăng/giảm.

## Chạy trên server

```bash
cd /path/to/yolo_fewshot
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/run_week28.py
.venv/bin/python -m unittest discover -s tests -v
```

Các nhánh chạy tuần tự. Process GPU `VLLM:Engine`, allocator cap16GiB, monitor ngắt job khi ghi nhận từ20GB. Bộ chạy resume theo artifact hoàn thành; không sửa config/code/cache giữa các lần resume. Calibration và màu được giữ nguyên khi chuyển sang protocol YOLO fixed-final15. Kết quả `runs/week28/` (YOLO mới: `detection_final15/`), báo cáo nhẹ `output/reports/week28_server.json`, `docs/WEEK28_STATUS.md`, `output/figures/week28_quality.png`. Bước kế tiếp là khóa cấu hình/protocol rồi mới đánh giá test/cross-source, ghi rõ AML khác cả nguồn và dòng bệnh.
