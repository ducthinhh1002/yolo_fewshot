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

Query: 200 ảnh mỗi tập, cân bằng hai lớp, chọn ngẫu nhiên cố định. Vì DE-ViT chạy khoảng 0,5 giây/ảnh, lượt này giới hạn ở 5 trial và 1, 5, 20 shot.

| Tập | Shot | Phương pháp | Macro-F1 (TB ± SD) | Sensitivity | Specificity | AUROC |
|---|---:|---|---:|---:|---:|---:|
| C-NMC test | 1 | DE-ViT | 43.55 ± 11.80% | 42.8% | 62.8% | 53.3% |
| C-NMC test | 1 | cosine prototype | 45.64 ± 9.86% | 32.4% | 67.8% | 51.4% |
| C-NMC test | 1 | linear head | 46.22 ± 10.85% | 33.6% | 67.8% | 51.7% |
| C-NMC test | 5 | DE-ViT | 44.04 ± 8.00% | 43.6% | 60.4% | 54.3% |
| C-NMC test | 5 | cosine prototype | 52.15 ± 5.73% | 52.8% | 52.8% | 55.3% |
| C-NMC test | 5 | linear head | 53.99 ± 4.60% | 50.4% | 59.4% | 57.7% |
| C-NMC test | 20 | DE-ViT | 54.32 ± 10.72% | 61.8% | 54.4% | 60.4% |
| C-NMC test | 20 | cosine prototype | 55.26 ± 5.14% | 55.6% | 55.8% | 56.7% |
| C-NMC test | 20 | linear head | 58.93 ± 8.39% | 62.8% | 55.8% | 62.4% |
| AML đã tách tế bào | 1 | DE-ViT | 43.86 ± 14.04% | 45.6% | 45.2% | 44.2% |
| AML đã tách tế bào | 1 | cosine prototype | 44.65 ± 11.67% | 32.4% | 64.2% | 50.2% |
| AML đã tách tế bào | 1 | linear head | 44.24 ± 11.06% | 31.0% | 65.8% | 51.0% |
| AML đã tách tế bào | 5 | DE-ViT | 48.76 ± 5.73% | 86.0% | 23.6% | 58.8% |
| AML đã tách tế bào | 5 | cosine prototype | 52.22 ± 15.26% | 67.0% | 42.0% | 57.6% |
| AML đã tách tế bào | 5 | linear head | 57.15 ± 11.36% | 67.0% | 53.2% | 63.1% |
| AML đã tách tế bào | 20 | DE-ViT | 52.42 ± 4.76% | 90.0% | 25.6% | 65.1% |
| AML đã tách tế bào | 20 | cosine prototype | 66.01 ± 2.09% | 78.6% | 54.8% | 73.1% |
| AML đã tách tế bào | 20 | linear head | 60.55 ± 6.85% | 61.8% | 61.6% | 70.7% |

Số lượt ảnh DE-ViT không trả về detection nào cho hem/ALL: 0.

## Giới hạn

- DE-ViT được thiết kế để phát hiện vật thể. Dùng nó phân loại ảnh một tế bào là cách áp dụng của nhóm, không phải benchmark gốc của tác giả.
- 5 trial và 200 ảnh mỗi tập nên sai số lớn hơn bảng 300 trial; SD phản ánh dao động theo support.
- Các phép so khác (LoRA, ProtoNet few-shot) không có trên đúng tập query rút gọn này nên không đưa vào bảng.

## Chạy lại

```powershell
$env:PYTHONUTF8 = "1"
.venv-devit\Scripts\python scripts\run_devit_classification.py --bccd
.venv-devit\Scripts\python scripts\run_devit_classification.py
.venv-devit\Scripts\python scripts\report_devit_classification.py
```

Cài đặt: clone DE-ViT vào `vendor/devit` ở commit `9cab390`, chạy `scripts/patch_devit_compat.py`, cài `requirements-devit.txt` vào `.venv-devit`, tải weight bằng `scripts/download_devit_weights.py`.
