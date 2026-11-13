# Chặng tiếp: detection trên BCCD test

Chạy trên môi trường thực nghiệm GPU1. Cấu hình đã khóa trước inference test; cùng 5 bộ support train (trial0–4), mỗi K ảnh chứa đúng K WBC box. Query cố định 72 ảnh test, 71 WBC box. Không chuyển demo theo yêu cầu.

| Phương pháp | Shot | AP50 mean ± SD (%) | AP50–95 mean ± SD (%) |
|---|---:|---:|---:|
| devit | 1 | 42.00 ± 6.87 | 22.90 ± 3.62 |
| devit | 5 | 49.81 ± 3.75 | 27.62 ± 2.04 |
| devit | 10 | 48.92 ± 1.57 | 27.40 ± 0.89 |
| devit | 20 | 48.98 ± 0.57 | 27.39 ± 0.31 |
| yolo_matched | 1 | 0.69 ± 0.03 | 0.18 ± 0.01 |
| yolo_matched | 5 | 22.07 ± 7.63 | 11.15 ± 4.99 |
| yolo_matched | 10 | 35.68 ± 28.29 | 17.28 ± 14.61 |
| yolo_matched | 20 | 61.87 ± 9.17 | 32.67 ± 7.00 |

## Lỗi ở 20-shot

Trung bình TP/FP/FN trên mỗi trial, ngưỡng confidence0,25 và IoU0,5 cố định trước test.

| Phương pháp | TP | FP | FN |
|---|---:|---:|---:|
| devit | 71.0 | 834.2 | 0.0 |
| yolo_matched | 33.2 | 32.6 | 37.8 |

## Giao thức và giới hạn

YOLO khởi tạo generic YOLO11n, huấn luyện đúng K support ảnh, lấy checkpoint cuối epoch15. Validation trong quá trình train tắt; Ultralytics có thể tính validation cuối nhưng không dùng để chọn checkpoint. Test chỉ dùng sau huấn luyện. DE-ViT dùng đầy đủ learned parameters từ checkpoint tác giả và thay prototype WBC, giữ 80 reference classes để thực hiện đúng model. Khác pretraining và kiến trúc nên chỉ ghép cặp ngân sách nhãn đích.

Chạy 5 support trial, chưa chạy toàn bộ300 trial detection. SD phản ánh đổi support, không là CI bệnh nhân; BCCD không có patient mapping và không có nhãn ung thư mỗi box. Các query ảnh lặp giữa trial không là mẫu độc lập. Không chọn lại ngưỡng hoặc siêu tham số bằng test.

## Đầu ra và bước tiếp theo

Báo cáo JSON có từng trial, số lỗi, hash model/code/data và bộ nhớ riêng process. Hình lỗi lấy trial0, 20-shot; chọn theo tổng FP+FN để minh họa lỗi nặng, không đại diện độ chính xác trung bình.

Đã có classification test/cross-source và detection test để tổng hợp phần kết quả. Bước kế tiếp là viết phân tích so sánh, giới hạn và kết luận đồ án, hoàn thiện báo cáo; không tiếp tục tuning trên test. Không chuyển demo.
