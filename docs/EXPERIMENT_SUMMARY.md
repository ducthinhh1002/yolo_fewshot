# Tổng hợp kết quả thực nghiệm

## Phân loại tế bào — 300 support trial

Macro-F1 trung bình ± SD; cùng support/query giữa baseline, head-only, ProtoNet và LoRA. Ngưỡng0,5 và cấu hình khóa trước test.

| Tập, 20-shot | Baseline | Head-only | ProtoNet | LoRA |
|---|---:|---:|---:|---:|
| cnmc | 58.11 ± 5.05% | 61.26 ± 4.23% | 60.36 ± 4.68% | 61.24 ± 4.19% |
| aml | 40.32 ± 8.14% | 39.36 ± 7.12% | 41.14 ± 8.93% | 40.81 ± 8.35% |

Trên C-NMC test, LoRA và head-only có điểm trung bình gần nhau; chưa có bằng chứng lợi ích rõ ràng riêng của adapter so với học head. ProtoNet/LoRA vẫn bị giới hạn khi đổi sang AML; AML thay cả nguồn và dòng bệnh nên không diễn giải như external validation cùng bệnh. Không chọn lại siêu tham số bằng các kết quả này.

## Phát hiện WBC — 5 support trial

| Phương pháp, 20-shot | AP50 | AP50–95 | FP/72 ảnh, conf0,25 | FN/71 box, conf0,25 |
|---|---:|---:|---:|---:|
| devit | 48.98 ± 0.57% | 27.39 ± 0.31% | 834.2 | 0.0 |
| yolo_matched | 61.87 ± 9.17% | 32.67 ± 7.00% | 32.6 | 37.8 |

AP và TP/FP/FN đo các mặt khác nhau, không dùng một chỉ số để bỏ qua các lỗi còn lại. Cùng ngân sách nhãn đích nhưng khác pretraining/kiến trúc. Detection chỉ có5 bộ support; cần ghi rõ hạn chế này thay vì gọi là300-trial benchmark.

## Giới hạn chung

C-NMC có patient-disjoint split; bootstrap bệnh nhân chỉ báo cáo điều kiện theo trial0. BCCD/AML thiếu mapping bệnh nhân nên không có CI bệnh nhân đáng tin cậy. SD giữa trial là dao động theo support trên cùng query, không là CI trên các bệnh nhân độc lập. BCCD đánh giá WBC, không phải cancer detection. Chế độ ghép detection/classification không có cancer ground truth từng box để đánh giá end-to-end.

Đối chứng màu và calibration tuần trước là kết quả development riêng. Primary final comparison dùng RGB gốc và ngưỡng0,5; không cộng các mức tăng từ các cấu hình khác nhau.

## Công việc tiếp theo

Hoàn thiện chương phương pháp, kết quả, phân tích lỗi và giới hạn; chọn hình minh họa từ artifact thực, ghi rõ giao thức và ngân sách nhãn. Rà soát trích dẫn/provenance và tính tái lập trước hạn30/12. Nếu thêm cấu hình mô hình, phải ghi là exploratory và dùng protocol đánh giá mới; không tiếp tục tối ưu để tăng điểm trên test đã xem. Theo yêu cầu, không chuyển demo.
