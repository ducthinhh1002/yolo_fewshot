# Đánh giá classification trên môi trường thực nghiệm

Đã hoàn thành 300 support trial × 4 mức shot × 4 phương pháp trên C-NMC test và AML. Support chỉ lấy từ C-NMC train; không dùng query để cập nhật mô hình, chọn ngưỡng hoặc siêu tham số. Ngưỡng chính cố định 0,5, RGB pad224. Cấu hình và hash mã nguồn được khóa trước inference.

## Macro-F1 trung bình ± SD (%)

| Tập | Phương pháp | 1-shot | 5-shot | 10-shot | 20-shot |
|---|---|---:|---:|---:|---:|
| cnmc | baseline | 45.25 ± 10.61 | 52.27 ± 7.29 | 55.26 ± 6.40 | 58.11 ± 5.05 |
| cnmc | head_only | 45.11 ± 10.56 | 53.90 ± 6.80 | 57.61 ± 5.70 | 61.26 ± 4.23 |
| cnmc | protonet | 45.31 ± 10.44 | 53.50 ± 6.94 | 56.97 ± 6.01 | 60.36 ± 4.68 |
| cnmc | lora | 45.07 ± 10.74 | 54.00 ± 6.71 | 57.71 ± 5.58 | 61.24 ± 4.19 |
| aml | baseline | 37.57 ± 7.37 | 39.60 ± 8.24 | 40.02 ± 8.18 | 40.32 ± 8.14 |
| aml | head_only | 37.68 ± 7.57 | 39.72 ± 8.39 | 39.74 ± 7.73 | 39.36 ± 7.12 |
| aml | protonet | 38.27 ± 8.13 | 39.85 ± 8.55 | 40.70 ± 8.54 | 41.14 ± 8.93 |
| aml | lora | 38.46 ± 7.54 | 40.26 ± 8.88 | 40.94 ± 8.55 | 40.81 ± 8.35 |

SD là dao động theo support trên cùng bộ query. CI 95% theo bệnh nhân C-NMC cho trial0 được lưu riêng trong JSON, bootstrap phân tầng lớp 2.000 lần; CI này có điều kiện theo bộ support trial0. AML không có mapping bệnh nhân nên không gán CI theo bệnh nhân.

## Giới hạn

AML dùng LYT/MYO, khác cả nguồn, dòng bệnh và độ trưởng thành tế bào: chỉ báo cáo như stress test; không coi là kiểm định B-ALL độc lập cùng bệnh. Checkpoint được tái tạo trên .23 do môi trường thực nghiệm hết quyền truy cập; không tuyên bố bitwise parity với môi trường cũ. Chưa chạy final test detection trên .23. Không chọn lại cấu hình sau khi xem kết quả test.

Kết quả đầy đủ sensitivity/specificity/AUROC/AUPRC và từng trial: `output/reports/final23_server.json`. GPU process `VLLM:Engine`, cap16GiB, monitor riêng PID ngắt tại20GB; toàn bộ inference/training trên môi trường thực nghiệm.
