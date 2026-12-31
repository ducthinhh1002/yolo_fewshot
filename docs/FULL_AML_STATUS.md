# Đánh giá khác nguồn với checkpoint full-data

> **Đính chính 22/11/2026:** kết quả dưới đây bị lỗi tiền xử lý. Mask Reinhard phủ gần như toàn bộ ảnh AML nền sáng. Giữ lại để truy vết, không dùng để kết luận về domain shift. Dùng [đánh giá đã sửa](LOCAL_CROSSSOURCE_STATUS.md).

Cả ba checkpoint được huấn luyện trên đủ3.455 ảnh C-NMC train và chọn bằng validation C-NMC. Lượt này giữ checkpoint đã khóa và ngưỡng0,5, dùng cùng Reinhard tham chiếu train và một view cho mỗi ảnh AML.

AML query gồm7.205 ảnh,3.937 LYT và3.268 MYO. ProtoNet tạo prototype từ toàn bộ ảnh C-NMC train qua projection đã học. Nhãn AML chỉ dùng để tính chỉ số sau dự đoán.

| Phương pháp | Macro-F1 AML | Sensitivity | Specificity | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|
| Classifier head | 35.89% | 0.52% | 99.95% | 64.14% | 60.49% |
| ProtoNet projection | 36.02% | 0.64% | 99.90% | 63.01% | 59.64% |
| LoRA + head | 59.16% | 28.21% | 96.90% | 77.39% | 75.30% |

## Ma trận nhầm lẫn

| Phương pháp | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Classifier head | 3935 | 2 | 3251 | 17 |
| ProtoNet projection | 3933 | 4 | 3247 | 21 |
| LoRA + head | 3815 | 122 | 2346 | 922 |

## Đối chiếu với C-NMC test

| Phương pháp | Macro-F1 C-NMC test | Macro-F1 AML | Chênh lệch (điểm %) |
|---|---:|---:|---:|
| Classifier head | 71.30% | 35.89% | -35.41 |
| ProtoNet projection | 69.53% | 36.02% | -33.52 |
| LoRA + head | 76.14% | 59.16% | -16.98 |

## Phạm vi diễn giải

AML dùng typical lymphocyte làm đối chứng và myeloblast làm bất thường. C-NMC huấn luyện cho B-ALL, nên phép thử này đồng thời thay nguồn ảnh, dòng bệnh và độ trưởng thành tế bào đối chứng. Không quy toàn bộ chênh lệch cho màu nhuộm hoặc kính hiển vi. Đây là stress test khác nguồn và dòng bệnh.

Một checkpoint full-data cho mỗi phương pháp, ngưỡng0,5 cố định. Không fit lại tham chiếu màu hoặc cập nhật trọng số bằng AML. Confidence chưa được hiệu chuẩn cho AML. Thiếu mapping bệnh nhân nên không xuất CI theo bệnh nhân.

Prefix cache được kiểm tra parity với forward đầy đủ. Đã nạp lại checkpoint và so sánh dự đoán từ ba ảnh AML gốc ở cả hai lớp với pipeline cache cho từng phương pháp. Hash checkpoint được đối chiếu trước và sau inference. Các checkpoint dùng chung C-NMC train và query AML.

Chi tiết chỉ số, hash config/data/checkpoint, kiểm tra dự đoán và bộ nhớ nằm trong `output/reports/full_aml.json`. Scores theo ảnh và cache nằm trong `runs/full_aml/`.
