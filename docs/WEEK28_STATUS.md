# Kết quả mốc 28/11–04/12

Mục tiêu: kiểm chứng chất lượng và độ ổn định; không mặc định mọi thay đổi đều tăng điểm. Thực hiện sớm theo yêu cầu ngày 03/11/2026, chỉ dùng train/validation.

## Calibration và ngưỡng quyết định

Chọn temperature/ngưỡng bằng 50 support trial đầu và nhóm bệnh nhân selection. Báo cáo trên 250 trial còn lại và nhóm bệnh nhân validation khác. Hai nhóm đã từng thuộc validation được xem ở mốc trước; đây là kiểm tra phát triển, không phải test độc lập. Temperature không đổi nhãn tại ngưỡng 0,5.

| Phương pháp, 20-shot | Macro-F1 gốc | Sau chọn ngưỡng | Brier gốc → hiệu chỉnh |
|---|---:|---:|---:|
| baseline | 60.66% | 61.88% | 0.2489 → 0.2347 |
| head_only | 64.00% | 62.05% | 0.2181 → 0.2180 |
| protonet | 63.06% | 61.51% | 0.2275 → 0.2227 |
| lora | 63.26% | 60.95% | 0.2408 → 0.2202 |

Ngưỡng chọn từ selection làm giảm macro-F1 evaluation ở 20-shot cho: head_only, protonet, lora. Không tự áp dụng ngưỡng mới cho tất cả mô hình. Brier thấp hơn thể hiện sai số bình phương của điểm dự đoán thấp hơn; không đồng nghĩa nhãn phân loại chính xác hơn.

Không so trực tiếp điểm trên nhóm evaluation 1.021 ảnh với điểm tuần trước trên toàn bộ 3.554 ảnh. Temperature tìm trong grid 0,05–20; giá trị nằm ở biên grid chưa chứng minh là tối ưu. Không mở rộng grid sau khi xem evaluation.

## Đối chứng màu trên baseline DINOv2 đóng băng

Ảnh gốc, ảnh xám và gray-world trên foreground (bỏ nền đen). Đây là thử nghiệm màu đơn giản, chưa phải chuẩn hóa stain chuyên biệt. Mỗi chế độ có 300 support trial; giữ cùng phân hoạch bệnh nhân/trial selection/evaluation như trên.

| Chế độ, 20-shot | Macro-F1 selection | Macro-F1 evaluation |
|---|---:|---:|---:|
| original | 64.37% | 60.66% |
| grayscale | 60.93% | 61.32% |
| gray_world_foreground | 66.03% | 61.33% |

Chế độ được chọn bằng selection thay đổi macro-F1 evaluation 20-shot +0.67 điểm phần trăm so với ảnh gốc. Mức chênh lệch nhỏ; chưa có CI theo bệnh nhân hoặc kiểm định ý nghĩa thống kê. Không cộng mức tăng này với kết quả chọn ngưỡng vì chưa chạy cấu hình kết hợp.

Chế độ được chọn tại 20-shot bằng selection: **gray_world_foreground**.

## Detection: 5 bộ support ghép cặp

Cùng 87 query validation, K ảnh có đúng K WBC box, trial 0–4. DE-ViT tái dùng trial0 tuần trước. YOLO chạy mới cả 5 trial, lấy checkpoint cuối epoch15; không chọn best trên validation. Tắt validation giữa các epoch để giảm overhead, vẫn đánh giá cuối và bằng COCO chung. Lượt trial1 chọn best-validation chạy dở đã dừng và loại khỏi báo cáo. Không trộn kết quả YOLO tuần trước vào mean/SD mới. SD phản ánh support sampling, không là CI bệnh nhân. Khác pretraining/kiến trúc; query vẫn là validation đã từng xem.

| Phương pháp | Shot | AP50 trung bình ± SD | AP50–95 trung bình ± SD |
|---|---:|---:|---:|
| devit | 1 | 37.93 ± 7.22% | 19.01 ± 3.50% |
| devit | 5 | 46.03 ± 3.62% | 23.01 ± 1.81% |
| devit | 10 | 44.97 ± 1.31% | 22.45 ± 0.66% |
| devit | 20 | 45.26 ± 0.50% | 22.61 ± 0.31% |
| yolo_matched | 1 | 0.49 ± 0.04% | 0.10 ± 0.01% |
| yolo_matched | 5 | 23.92 ± 11.50% | 12.15 ± 6.62% |
| yolo_matched | 10 | 37.53 ± 31.15% | 19.59 ± 17.05% |
| yolo_matched | 20 | 66.96 ± 9.26% | 37.08 ± 4.74% |

### Phát hiện nhầm và bỏ sót ở 20-shot

Trung bình số TP/FP/FN trên 87 ảnh mỗi trial, confidence 0,25 và IoU 0,5 cố định; không chọn ngưỡng để tối ưu bảng này.

| Phương pháp | TP | FP | FN |
|---|---:|---:|---:|
| devit | 85.6 | 996.8 | 1.4 |
| yolo_matched | 50.4 | 50.0 | 36.6 |

## Giới hạn và bước tiếp theo

Phân hoạch theo bệnh nhân nên tỷ lệ lớp theo ảnh vẫn khác: selection {'1': 1775, '0': 758}, evaluation {'1': 622, '0': 399} (0: hem, 1: all). Có 8 bệnh nhân selection và 6 evaluation. Tập bệnh nhân nhỏ và tỷ lệ lớp khác có thể ảnh hưởng tính chuyển giao của ngưỡng; chưa có kiểm định nguyên nhân hoặc CI bệnh nhân trong mốc này.

Chưa tuning rank/LR LoRA hoặc chuẩn hóa stain chuyên biệt. Chưa tự đưa thay đổi vào demo hoặc chốt mô hình chỉ vì tăng điểm trên một nhóm validation. Xem kết quả selection/evaluation, ưu tiên cấu hình ổn định, đóng băng cấu hình và protocol trước khi đánh giá test/cross-source. AML có khác cả nguồn và dòng bệnh, phải báo cáo như stress test. Không có bảo đảm đạt một mức tăng điểm cố định.

Toàn bộ unittest trên server đã đạt; log: `runs/week28/tests.log`.
