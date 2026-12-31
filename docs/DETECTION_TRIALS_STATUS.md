# Detection WBC trên BCCD test, 30 trial

Chạy lại trên RTX 4060 Laptop. Cùng giao thức với lượt 5 trial trên server (`configs/detection23.json`): K ảnh support có đúng K box WBC, YOLO11n khởi tạo chung, 15 epoch, checkpoint cuối; DE-ViT checkpoint gốc với prototype WBC. Query là toàn bộ 72 ảnh BCCD test (71 WBC). BCCD test đã xem ở lượt trước nên đây là đánh giá bổ sung về độ dao động theo support.

## Kết quả

| Phương pháp | K | AP50 trung bình ± SD | CI95 bootstrap theo trial | Min–max | AP50-95 | FP / FN ở conf 0,25 |
|---|---:|---:|---:|---:|---:|---:|
| DE-ViT | 1 | 44.85 ± 7.69 | 42.2–47.5 | 31.7–59.8 | 24.52 ± 4.46 | 815.7 / 1.5 |
| DE-ViT | 5 | 47.96 ± 4.20 | 46.5–49.5 | 40.5–57.9 | 26.56 ± 2.41 | 828.5 / 0.9 |
| DE-ViT | 10 | 48.21 ± 2.92 | 47.2–49.3 | 41.4–56.1 | 26.88 ± 1.62 | 831.1 / 0.6 |
| DE-ViT | 20 | 48.17 ± 1.64 | 47.6–48.7 | 43.1–50.4 | 26.99 ± 0.97 | 832.4 / 0.2 |
| YOLO11n, 15 epoch | 1 | 0.68 ± 0.04 | 0.7–0.7 | 0.6–0.7 | 0.18 ± 0.01 | 45.5 / 71.0 |
| YOLO11n, 15 epoch | 5 | 17.93 ± 12.89 | 13.6–22.6 | 0.6–50.0 | 8.45 ± 6.89 | 509.6 / 45.5 |
| YOLO11n, 15 epoch | 10 | 30.33 ± 24.01 | 22.1–39.1 | 0.6–69.8 | 15.06 ± 13.50 | 61.1 / 53.7 |
| YOLO11n, 15 epoch | 20 | 66.29 ± 17.51 | 59.9–72.4 | 29.1–91.8 | 37.47 ± 13.46 | 102.8 / 23.5 |

## So với server, cùng support trial 0–4

| Phương pháp | K | Server AP50 | Local AP50 | Lệch tuyệt đối lớn nhất giữa hai lần chạy |
|---|---:|---:|---:|---:|
| DE-ViT | 1 | 42.00 | 42.13 | 0.48 |
| DE-ViT | 5 | 49.81 | 49.77 | 0.15 |
| DE-ViT | 10 | 48.92 | 48.90 | 0.08 |
| DE-ViT | 20 | 48.98 | 48.94 | 0.25 |
| YOLO11n, 15 epoch | 1 | 0.69 | 0.69 | 0.04 |
| YOLO11n, 15 epoch | 5 | 22.07 | 20.53 | 9.22 |
| YOLO11n, 15 epoch | 10 | 35.68 | 33.14 | 10.79 |
| YOLO11n, 15 epoch | 20 | 61.87 | 68.31 | 13.67 |

## Kết luận

- DE-ViT không train nên lặp lại được: lệch tối đa 0.48 điểm AP50 so với server trên cùng support.
- YOLO few-shot không lặp lại được: cùng support, cùng seed, lệch tới 13.67 điểm. Train 15 epoch trên vài ảnh khuếch đại sai khác nhỏ của GPU. Với YOLO full data, AP50 val trùng server tới 10 chữ số, nên đây là bất ổn của chế độ few-shot chứ không phải lỗi port.
- Kết luận chính giữ nguyên: dưới 20 ảnh DE-ViT tốt hơn, ở 20 ảnh YOLO vượt nhưng dao động lớn; lịch train dài (≤100 epoch, chọn theo val) quan trọng hơn số nhãn.

## Chạy lại

```powershell
.venv-devit\Scripts\python scripts\run_detection_trials.py
.venv\Scripts\python scripts\report_detection_trials.py
```
