# Giao thức v1.1: LoRA có xoay/lật, ensemble theo CV bệnh nhân, test mới

Chạy trên RTX 4060 Laptop. Mọi lựa chọn (epoch, hiệu chuẩn, ngưỡng) dùng điểm out-of-fold của 5 fold theo bệnh nhân trên C-NMC train+val. Trọng số, hiệu chuẩn và ngưỡng được khóa hash trước khi đọc nhãn preliminary test lần đầu tiên và duy nhất.

## Kết quả chính: C-NMC preliminary test

1820 ảnh, 27 bệnh nhân không có trong train/val/test. Bệnh nhân 55 bị loại trước khi đọc nhãn vì có 6 ảnh trùng pixel với ảnh validation.

Cấu hình chính v1.1 đạt **52.29%** macro-F1, so với 59.92% của LoRA tuần trước trên cùng ảnh (-7.63 điểm).

| Cấu hình | Macro-F1 | CI95 bệnh nhân | Sensitivity | Specificity | AUROC |
|---|---:|---:|---:|---:|---:|
| previous_lora (week 1, no TTA) | 59.92% | 52.8–64.7 | 92.24% | 28.70% | 67.45% |
| previous_lora + D8 TTA | 59.78% | 52.3–64.6 | 93.34% | 27.62% | 68.23% |
| cv_lora_ensemble + D8 TTA | 53.36% | 46.7–58.3 | 96.84% | 16.51% | 68.68% |
| multi-layer D8 SVM | 55.11% | 49.1–59.1 | 94.20% | 20.37% | 65.84% |
| v1.1 ensemble, threshold 0.5 | 51.94% | 45.6–56.7 | 98.21% | 14.04% | 67.75% |
| v1.1 ensemble, selected threshold (primary) | 52.29% | 46.1–56.8 | 98.12% | 14.51% | 67.75% |
| size only | 58.71% | 49.6–64.7 | 85.15% | 32.56% | 58.92% |

### Vì sao kết quả trên bệnh nhân mới giảm

Diện tích tế bào (trung vị % ảnh, mask nền đen). Ở bệnh nhân mới, tế bào bình thường to gần bằng tế bào ALL, nên mô hình dựa vào kích thước gọi phần lớn tế bào bình thường là bất thường (specificity sụp).

| Tập | Bình thường (hem) | ALL |
|---|---:|---:|
| C-NMC train | 11.8% | 17.1% |
| C-NMC val | 11.7% | 18.2% |
| C-NMC test | 13.2% | 18.4% |
| Preliminary test | 16.0% | 17.2% |

Các cải tiến v1.1 (xoay/lật, ensemble, SVM nhiều lớp) tăng điểm trên các bệnh nhân giống tập phát triển nhưng không khắc phục shortcut kích thước, nên không tổng quát hóa sang bệnh nhân mới.

## C-NMC test cũ (đã xem trước)

| Cấu hình | Macro-F1 | CI95 bệnh nhân | Sensitivity | Specificity | AUROC |
|---|---:|---:|---:|---:|---:|
| previous_lora (week 1, no TTA) | 75.97% | 63.6–82.6 | 93.41% | 54.63% | 83.06% |
| previous_lora + D8 TTA | 76.03% | 62.9–83.2 | 94.34% | 53.44% | 83.44% |
| cv_lora_ensemble + D8 TTA | 78.94% | 66.1–86.4 | 95.40% | 57.84% | 84.45% |
| multi-layer D8 SVM | 78.14% | 65.0–85.9 | 92.31% | 60.77% | 84.57% |
| v1.1 ensemble, threshold 0.5 | 78.79% | 65.9–86.2 | 96.87% | 55.36% | 85.40% |
| v1.1 ensemble, selected threshold (primary) | 78.99% | 66.0–86.4 | 96.58% | 56.19% | 85.40% |
| size only | 70.02% | 56.8–79.6 | 80.79% | 59.58% | 76.95% |

## AML đã tách tế bào (đã xem trước)

| Cấu hình | Macro-F1 | CI95 bệnh nhân | Sensitivity | Specificity | AUROC |
|---|---:|---:|---:|---:|---:|
| previous_lora (week 1, no TTA) | 69.57% | – | 97.67% | 48.06% | 84.47% |
| previous_lora + D8 TTA | 69.44% | – | 97.83% | 47.75% | 85.09% |
| cv_lora_ensemble + D8 TTA | 64.30% | – | 97.22% | 40.18% | 74.84% |
| multi-layer D8 SVM | 56.63% | – | 98.78% | 28.45% | 72.39% |
| v1.1 ensemble, threshold 0.5 | 60.88% | – | 98.96% | 34.19% | 74.41% |
| v1.1 ensemble, selected threshold (primary) | 61.70% | – | 98.87% | 35.41% | 74.41% |
| size only | 75.15% | – | 93.91% | 60.02% | 85.16% |

## Out-of-fold trên C-NMC train+val (cơ sở chọn cấu hình)

| Cấu hình | Macro-F1 | CI95 bệnh nhân | Sensitivity | Specificity | AUROC |
|---|---:|---:|---:|---:|---:|
| lora_view0 | 83.89% | 77.7–88.1 | 90.09% | 77.30% | 90.10% |
| lora_tta | 85.31% | 79.3–89.5 | 91.64% | 78.17% | 91.21% |
| svm | 85.12% | 78.8–89.4 | 89.92% | 80.58% | 92.04% |
| ensemble_calibrated_at_0.5 | 86.83% | 80.3–91.0 | 94.73% | 76.60% | 92.40% |
| ensemble_calibrated_at_threshold | 87.02% | 80.7–91.1 | 94.35% | 77.69% | 92.40% |
| size_only | 77.65% | 70.9–82.8 | 81.96% | 75.20% | 84.68% |

Ngưỡng chọn trên out-of-fold: 0.52. Epoch tốt nhất mỗi fold: [25, 8, 2, 5, 23] (LoRA không xoay trước đây dừng ở epoch 3).

## AML: thích nghi bằng vài ảnh AML có nhãn

Query cố định 3602 ảnh AML, 300 lần lấy support từ phần còn lại. Siêu tham số khóa trước khi chạy. AML không có mã bệnh nhân nên support và query có thể cùng bệnh nhân, số liệu có thể lạc quan.

| Ảnh AML có nhãn mỗi lớp | Phương pháp | Macro-F1 | Sensitivity | Specificity |
|---:|---|---:|---:|---:|
| 0 | source v1.1 ensemble (no target labels) | 61.52% ± nan | 99.02% | 35.06% |
| 0 | source logistic regression (no target labels) | 63.60% ± nan | 92.41% | 42.07% |
| 1 | source ensemble + threshold from target support | 62.81% ± 3.74 | 90.77% | 43.55% |
| 1 | target-only prototype | 61.54% ± 10.02 | 64.94% | 60.63% |
| 1 | target-only logistic regression | 61.06% ± 11.22 | 57.35% | 67.44% |
| 1 | source + target, L2-SP | 66.19% ± 5.22 | 77.83% | 58.14% |
| 5 | source ensemble + threshold from target support | 65.50% ± 3.65 | 83.76% | 52.59% |
| 5 | target-only prototype | 73.02% ± 5.64 | 79.07% | 68.29% |
| 5 | target-only logistic regression | 77.58% ± 5.73 | 77.09% | 78.50% |
| 5 | source + target, L2-SP | 74.54% ± 4.07 | 80.88% | 69.68% |
| 10 | source ensemble + threshold from target support | 67.33% ± 2.32 | 84.63% | 54.17% |
| 10 | target-only prototype | 75.30% ± 5.06 | 81.30% | 70.47% |
| 10 | target-only logistic regression | 83.81% ± 3.82 | 82.96% | 84.83% |
| 10 | source + target, L2-SP | 79.60% ± 3.40 | 83.55% | 76.54% |
| 20 | source ensemble + threshold from target support | 67.98% ± 1.63 | 85.50% | 54.36% |
| 20 | target-only prototype | 75.33% ± 4.52 | 82.09% | 69.79% |
| 20 | target-only logistic regression | 88.26% ± 2.39 | 87.55% | 89.05% |
| 20 | source + target, L2-SP | 83.05% ± 2.52 | 85.97% | 80.78% |
| 50 | source ensemble + threshold from target support | 68.59% ± 0.77 | 85.18% | 55.43% |
| 50 | target-only prototype | 75.85% ± 3.40 | 82.05% | 70.74% |
| 50 | target-only logistic regression | 91.95% ± 1.23 | 91.60% | 92.36% |
| 50 | source + target, L2-SP | 86.97% ± 1.46 | 88.67% | 85.67% |

## Giới hạn

- Preliminary test cùng nguồn C-NMC với train, nên đo tổng quát hóa sang bệnh nhân mới, không phải sang phòng xét nghiệm mới.
- C-NMC test cũ và AML đã được xem ở các lượt trước nên chỉ là đánh giá bổ sung.
- Ngưỡng và hiệu chuẩn chọn trên C-NMC. Trên AML, điểm vẫn chưa hiệu chuẩn.
- Mỗi fold một seed. Đường cong và SD thể hiện dao động theo support, không phải CI bệnh nhân.

## Chạy lại

```powershell
.venv\Scripts\python scripts\run_v11.py --stage all
.venv\Scripts\python scripts\report_v11.py
```
