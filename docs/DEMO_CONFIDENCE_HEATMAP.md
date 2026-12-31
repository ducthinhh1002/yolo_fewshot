# Độ tin cậy và heatmap của prototype

Prototype chạy trên GPU local bằng `scripts/serve_local_demo.py`, dùng checkpoint Reinhard + aug, seed 20261115. Số liệu tạo bằng `scripts/calibrate_demo.py` và lưu ở `runs/local_crosssource/demo_calibration.json`.

## Độ tin cậy

Độ tin cậy là xác suất của lớp được dự đoán. ECE đo chênh lệch trung bình giữa độ tin cậy và tỷ lệ đúng thực tế (15 nhóm), càng thấp càng tốt.

| LoRA | Độ tin cậy TB | Tỷ lệ đúng | ECE | Brier |
|---|---:|---:|---:|---:|
| C-NMC val, điểm gốc | 81,8% | 87,5% | 6,0% | 0,099 |
| C-NMC test cũ, điểm gốc | 81,2% | 81,5% | **2,1%** | 0,135 |
| C-NMC test cũ, temperature fit trên val (T = 0,71) | 87,0% | 81,5% | 5,7% | 0,138 |
| Preliminary test (bệnh nhân mới), điểm gốc | 78,5% | 69,6% | **10,5%** | 0,216 |
| Preliminary test, temperature fit trên val | 84,5% | 69,6% | 16,4% | 0,233 |
| Preliminary test, temperature fit trên val + test cũ (T = 0,84) | 81,6% | 69,6% | 13,7% | 0,224 |

- **LoRA và ProtoNet giữ điểm gốc.** Temperature fit trên val (chỉ 3 bệnh nhân bình thường) làm độ tin cậy trên dữ liệu khác kém đi, kể cả khi fit trên val + test cũ.
- **Trên bệnh nhân mới, mô hình quá tự tin khoảng 9 điểm.** Đây là hệ quả của shortcut kích thước tế bào, không sửa được bằng thay đổi thang điểm. Demo hiển thị cảnh báo này kèm số liệu.
- **Baseline cosine dùng temperature T = 0,104 fit trên val.** Điểm gốc của nó luôn gần 0,5 (ECE 26,2%), sau hiệu chuẩn ECE trên val còn 2,3%.
- **Temperature không đổi nhãn dự đoán.** Mọi chỉ số phân loại đã báo cáo giữ nguyên.
- **Cảnh báo kích thước:** demo báo khi diện tích tế bào nằm ngoài khoảng 1–99% của tập huấn luyện (8,1–24,5% khung ảnh 450×450).

## Heatmap

Heatmap cũ dùng |Input × Gradient|. Sau chuẩn hóa ImageNet, pixel nền đen có giá trị khác 0, nên nền được gán điểm dù không mang thông tin về tế bào.

Heatmap mới dùng **Integrated Gradients với mốc là ảnh đen** (16 bước). Pixel nền trùng mốc nên có điểm bằng 0 theo định nghĩa. Nếu mô hình dựa vào kích thước, phần viền tế bào vẫn được tô sáng.

| Trên 60 ảnh C-NMC val, LoRA | Phần điểm nằm trong tế bào |
|---|---:|
| Input × Gradient (cũ) | 42,6% (thấp nhất 28,7%) |
| Integrated Gradients, mốc đen (mới) | 99,6% (thấp nhất 99,3%) |

Trên 60 ảnh này không có nhãn nào bị lật so với điểm lúc train. Ảnh nền sáng (AML, ảnh nhiều tế bào) được hiển thị sau khi tách tế bào khỏi nền, tức đúng ảnh mô hình nhận vào.

Heatmap thể hiện độ nhạy của điểm mô hình, không phải vùng tổn thương đã được xác nhận.
