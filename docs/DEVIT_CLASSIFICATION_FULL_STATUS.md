# DE-ViT trên máy local và trong bài phân loại tế bào

## Chạy được trên Windows, tái lập kết quả server

Mã tác giả ở commit đã pin, checkpoint chính thức (SHA-256 khớp bản ghi trên server). Không build extension C++: phần đó chỉ phục vụ box xoay và deformable conv, DE-ViT không gọi tới. Script thay bằng stub, nếu bị gọi sẽ báo lỗi.

| Shot | AP50 BCCD val trên máy local | AP50 server (tuần 21) | Giây/ảnh |
|---:|---:|---:|---:|
| 1 | 28.30% | 28.24% | 0.54 |
| 5 | 39.84% | 39.88% | 0.53 |
| 10 | 42.84% | 42.67% | 0.51 |
| 20 | 44.60% | 44.61% | 0.54 |

## Cùng bài phân loại hem/ALL với các phương pháp khác

Prototype hem và ALL lấy từ K tế bào support của trial 0–4 (episode chuẩn), trung bình đặc trưng patch của DE-ViT trong mask tế bào. Checkpoint không fine-tune. Mỗi ảnh: p(ALL) = điểm detection cao nhất của ALL / (tổng điểm cao nhất của ALL và hem), ngưỡng 0,5. Cosine prototype và linear head dùng DINOv2 đóng băng trên **đúng cùng support và cùng ảnh query**, cùng tiền xử lý Reinhard (AML tách tế bào trước).

Query: 500 ảnh mỗi tập, cân bằng hai lớp, chọn ngẫu nhiên cố định. Lượt đầy đủ: 5 trial, 1, 5, 10, 20 shot.

| Tập | Shot | Phương pháp | Macro-F1 (TB ± SD) | Sensitivity | Specificity | AUROC |
|---|---:|---|---:|---:|---:|---:|
| C-NMC test | 1 | DE-ViT | 43.82 ± 8.12% | 42.4% | 62.6% | 55.0% |
| C-NMC test | 1 | cosine prototype | 48.81 ± 8.81% | 35.4% | 70.1% | 54.0% |
| C-NMC test | 1 | linear head | 49.09 ± 9.51% | 36.0% | 70.1% | 54.0% |
| C-NMC test | 5 | DE-ViT | 46.72 ± 7.66% | 46.2% | 61.8% | 58.2% |
| C-NMC test | 5 | cosine prototype | 55.44 ± 6.05% | 55.5% | 56.9% | 59.1% |
| C-NMC test | 5 | linear head | 57.12 ± 5.78% | 53.8% | 62.2% | 61.5% |
| C-NMC test | 10 | DE-ViT | 54.55 ± 3.40% | 56.2% | 57.9% | 62.8% |
| C-NMC test | 10 | cosine prototype | 58.30 ± 5.77% | 57.4% | 60.1% | 62.5% |
| C-NMC test | 10 | linear head | 59.71 ± 5.66% | 58.6% | 61.6% | 64.3% |
| C-NMC test | 20 | DE-ViT | 54.85 ± 8.74% | 61.6% | 54.9% | 63.7% |
| C-NMC test | 20 | cosine prototype | 59.39 ± 3.17% | 60.8% | 58.6% | 62.9% |
| C-NMC test | 20 | linear head | 63.09 ± 6.94% | 65.6% | 61.2% | 66.7% |
| AML đã tách tế bào | 1 | DE-ViT | 43.04 ± 15.94% | 46.6% | 42.8% | 43.8% |
| AML đã tách tế bào | 1 | cosine prototype | 46.94 ± 11.08% | 35.8% | 65.5% | 53.6% |
| AML đã tách tế bào | 1 | linear head | 46.20 ± 10.92% | 33.7% | 67.6% | 54.5% |
| AML đã tách tế bào | 5 | DE-ViT | 45.22 ± 4.90% | 84.1% | 19.5% | 56.8% |
| AML đã tách tế bào | 5 | cosine prototype | 54.36 ± 15.67% | 69.1% | 44.1% | 57.6% |
| AML đã tách tế bào | 5 | linear head | 57.18 ± 12.58% | 67.8% | 52.6% | 62.5% |
| AML đã tách tế bào | 10 | DE-ViT | 43.81 ± 6.95% | 77.1% | 20.3% | 51.0% |
| AML đã tách tế bào | 10 | cosine prototype | 52.69 ± 13.77% | 53.6% | 57.4% | 58.5% |
| AML đã tách tế bào | 10 | linear head | 51.76 ± 12.46% | 53.9% | 55.0% | 58.8% |
| AML đã tách tế bào | 20 | DE-ViT | 48.65 ± 5.32% | 87.8% | 21.6% | 59.9% |
| AML đã tách tế bào | 20 | cosine prototype | 65.69 ± 3.64% | 79.6% | 53.4% | 73.1% |
| AML đã tách tế bào | 20 | linear head | 61.58 ± 5.61% | 61.4% | 64.0% | 69.8% |

Số lượt ảnh DE-ViT không trả về detection nào cho hem/ALL: 0.

## Giới hạn

- DE-ViT được thiết kế để phát hiện vật thể. Dùng nó phân loại ảnh một tế bào là cách áp dụng của nhóm, không phải benchmark gốc của tác giả.
- 5 trial và 500 ảnh mỗi tập nên sai số lớn hơn bảng 300 trial; SD phản ánh dao động theo support.
- Các phép so khác (LoRA, ProtoNet few-shot) không có trên đúng tập query rút gọn này nên không đưa vào bảng.

## Chạy lại

```powershell
$env:PYTHONUTF8 = "1"
.venv-devit\Scripts\python scripts\run_devit_classification.py --bccd
.venv-devit\Scripts\python scripts\run_devit_classification.py --full
.venv-devit\Scripts\python scripts\report_devit_classification.py --full
```

Cài đặt: clone DE-ViT vào `vendor/devit` ở commit `9cab390`, chạy `scripts/patch_devit_compat.py`, cài `requirements-devit.txt` vào `.venv-devit`, tải weight bằng `scripts/download_devit_weights.py`.
