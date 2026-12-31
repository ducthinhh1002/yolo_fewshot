# Đánh giá khác nguồn sau khi sửa tiền xử lý

Chạy trên RTX 4060 Laptop 8GB. Head, ProtoNet và LoRA là trung bình 3 seed trên cả 5 cấu hình màu. Cosine là tất định.

## Kết luận

- Mask Reinhard cũ (`max RGB > 15`) phủ gần như toàn bộ ảnh AML nền sáng. Bảng trong `FULL_AML_STATUS.md` không dùng để kết luận về domain shift.
- Với Reinhard + aug, tách tế bào đưa Head trên AML từ 35.90% lên 71.64%, LoRA từ 52.98% lên 71.33%.
- Ảnh AML nguyên, không Reinhard, cũng chỉ đạt 35.33% với Head. Phần cải thiện đến từ tách nền. Reinhard không cho thêm lợi ích rõ: chỉ tách nền đạt 72.91%.
- **Đối chứng chỉ dùng kích thước tế bào đạt 76.31% trên AML**. Chỉ LoRA train Gốc, AML tách tế bào, vượt nó: 78.78% (+2.47 điểm). Khi crop bỏ kích thước, Head còn 50.27%, LoRA còn 47.96%. Model vẫn dựa chủ yếu vào kích thước khi sang AML.

## AML, 7.205 ảnh, ngưỡng 0,5

| Train | AML đầu vào | Phương pháp | Macro-F1 | Sensitivity | Specificity | AUROC |
|---|---|---|---:|---:|---:|---:|
| Reinhard | tách + Reinhard | Cosine | 66.70% | 83.94% | 52.91% | 74.18% |
| Reinhard | tách + Reinhard | Head | 70.69% | 71.41% | 70.30% | 78.39% |
| Reinhard | tách + Reinhard | ProtoNet | 72.45% | 77.41% | 68.50% | 80.08% |
| Reinhard | tách + Reinhard | LoRA | 71.90% | 95.95% | 53.04% | 83.82% |
| Reinhard + aug | tách + Reinhard | Cosine | 66.78% | 83.90% | 53.06% | 74.08% |
| Reinhard + aug | tách + Reinhard | Head | 71.64% | 71.61% | 71.90% | 79.63% |
| Reinhard + aug | tách + Reinhard | ProtoNet | 73.28% | 80.00% | 67.78% | 81.09% |
| Reinhard + aug | tách + Reinhard | LoRA | 71.33% | 96.06% | 52.40% | 83.09% |
| Reinhard | Reinhard mask lỗi | Cosine | 36.03% | 0.64% | 99.95% | 61.87% |
| Reinhard | Reinhard mask lỗi | Head | 35.98% | 0.60% | 99.93% | 64.96% |
| Reinhard | Reinhard mask lỗi | ProtoNet | 36.05% | 0.67% | 99.88% | 64.86% |
| Reinhard | Reinhard mask lỗi | LoRA | 57.77% | 29.63% | 93.83% | 74.49% |
| Reinhard + aug | Reinhard mask lỗi | Cosine | 36.00% | 0.61% | 99.97% | 61.53% |
| Reinhard + aug | Reinhard mask lỗi | Head | 35.90% | 0.52% | 99.96% | 64.10% |
| Reinhard + aug | Reinhard mask lỗi | ProtoNet | 36.26% | 0.88% | 99.85% | 64.97% |
| Reinhard + aug | Reinhard mask lỗi | LoRA | 52.98% | 30.39% | 86.06% | 71.31% |
| Gốc | ảnh nguyên | Cosine | 35.33% | 0.00% | 100.00% | 63.32% |
| Gốc | ảnh nguyên | Head | 35.33% | 0.00% | 100.00% | 63.16% |
| Gốc | ảnh nguyên | ProtoNet | 35.42% | 0.08% | 99.99% | 63.50% |
| Gốc | ảnh nguyên | LoRA | 38.38% | 2.94% | 99.60% | 75.84% |
| Color aug | ảnh nguyên | Cosine | 35.33% | 0.00% | 100.00% | 63.18% |
| Color aug | ảnh nguyên | Head | 35.33% | 0.00% | 100.00% | 62.89% |
| Color aug | ảnh nguyên | ProtoNet | 41.84% | 8.32% | 97.21% | 65.99% |
| Color aug | ảnh nguyên | LoRA | 49.20% | 27.18% | 87.78% | 76.23% |
| Gốc | tách tế bào | Cosine | 65.70% | 88.25% | 48.16% | 76.21% |
| Gốc | tách tế bào | Head | 72.91% | 71.14% | 74.74% | 81.18% |
| Gốc | tách tế bào | ProtoNet | 72.48% | 68.34% | 76.67% | 81.45% |
| Gốc | tách tế bào | LoRA | 78.78% | 85.62% | 73.13% | 87.73% |
| Color aug | tách tế bào | Cosine | 65.38% | 88.68% | 47.35% | 75.92% |
| Color aug | tách tế bào | Head | 73.28% | 76.60% | 70.60% | 81.05% |
| Color aug | tách tế bào | ProtoNet | 71.85% | 79.61% | 65.58% | 80.59% |
| Color aug | tách tế bào | LoRA | 71.50% | 91.29% | 55.99% | 81.58% |
| Reinhard + aug, bỏ kích thước | tách + Reinhard + crop | Cosine | 46.73% | 92.50% | 18.59% | 64.06% |
| Reinhard + aug, bỏ kích thước | tách + Reinhard + crop | Head | 50.27% | 84.48% | 27.04% | 54.73% |
| Reinhard + aug, bỏ kích thước | tách + Reinhard + crop | ProtoNet | 51.43% | 82.98% | 29.43% | 56.29% |
| Reinhard + aug, bỏ kích thước | tách + Reinhard + crop | LoRA | 47.96% | 95.57% | 18.99% | 57.49% |
| Chỉ kích thước | tách tế bào | Logistic regression | 76.31% | 97.22% | 59.54% | 89.12% |

## C-NMC validation, dùng chọn checkpoint

| Train | Cosine | Head | ProtoNet | LoRA |
|---|---:|---:|---:|---:|
| Gốc | 77.63% | 84.18% | 83.69% | 85.59% |
| Color aug | 78.06% | 84.04% | 83.94% | 86.04% |
| Reinhard | 77.96% | 83.98% | 83.56% | 85.53% |
| Reinhard + aug | 78.77% | 83.95% | 83.76% | 85.50% |
| Reinhard + aug, bỏ kích thước | 77.94% | 83.22% | 82.72% | 84.73% |

Chỉ kích thước: 80.43% (CI95 theo bệnh nhân 72.0–88.1%).

## C-NMC test, đã xem ở các lượt trước

| Train | Cosine | Head | ProtoNet | LoRA |
|---|---:|---:|---:|---:|
| Gốc | 63.51% | 71.00% | 72.11% | 74.65% |
| Color aug | 63.68% | 70.83% | 75.75% | 76.26% |
| Reinhard | 63.75% | 71.00% | 70.46% | 75.70% |
| Reinhard + aug | 64.14% | 71.14% | 71.15% | 75.26% |
| Reinhard + aug, bỏ kích thước | 61.68% | 68.12% | 69.80% | 73.48% |

Chỉ kích thước: 69.96% (CI95 theo bệnh nhân 56.8–79.4%).

## Cần bao nhiêu ảnh mỗi lớp

Head trên DINOv2 đóng băng, Reinhard + aug, 300 bộ support lồng nhau. K ≤ 20 trùng episode chuẩn của repo.

| Ảnh mỗi lớp | C-NMC val | C-NMC test | AML đã tách |
|---:|---:|---:|---:|
| 1 | 47.52 ± 13.78% | 45.58 ± 10.59% | 51.21 ± 11.94% |
| 5 | 58.28 ± 10.99% | 54.54 ± 6.90% | 54.00 ± 10.28% |
| 10 | 62.92 ± 8.99% | 58.53 ± 5.63% | 56.95 ± 10.07% |
| 20 | 66.70 ± 6.83% | 62.08 ± 4.15% | 59.21 ± 8.98% |
| 50 | 70.28 ± 4.41% | 65.86 ± 2.70% | 61.68 ± 8.32% |
| 100 | 72.28 ± 2.97% | 68.19 ± 1.75% | 63.27 ± 6.93% |
| 200 | 74.56 ± 1.98% | 69.90 ± 1.19% | 65.95 ± 5.54% |
| 400 | 78.23 ± 1.18% | 71.39 ± 0.83% | 70.19 ± 3.97% |

## Giao thức và giới hạn

- Tách tế bào chọn trên BCCD train và kiểm tra trên BCCD val (IoU khung trung bình 0,792). Bốn ảnh AML đã được xem khi chẩn đoán lỗi. Nhãn và điểm AML không dùng để chọn tham số.
- Checkpoint chọn bằng C-NMC val và khóa hash trước khi inference test/AML. Test và AML đều đã xem ở lượt trước nên đây là đánh giá bổ sung.
- Lượt đủ 15 LoRA (`configs/local_crosssource_full.json`). Cùng seed 20261115, Reinhard + aug cho model khác lượt 1 model trước (GPU không tất định): val 85,91% so với 85,30%, AML 63,17% so với 69,57%. Seed nên được hiểu là một lần lấy mẫu, không phải bản sao chính xác.
- AML khác cả nguồn, dòng bệnh và loại tế bào âm tính, không có mã bệnh nhân. C-NMC val chỉ có 3 bệnh nhân lớp bình thường.
- SD của đường cong là dao động theo support, không phải CI theo bệnh nhân.

## Chạy lại

```powershell
.venv\Scripts\python scripts\run_local_crosssource.py --config configs\local_crosssource_full.json --stage all
.venv\Scripts\python scripts\report_local_crosssource.py --full
```
