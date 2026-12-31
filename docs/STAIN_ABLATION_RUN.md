# Chặng chuẩn hóa màu nhuộm và augmentation

Mục tiêu là hoàn thành đối chứng bốn cấu hình đã ghi trong giao thức dự án và đo tác dụng của màu sắc trên classification validation.

| Bước | Công việc | Đầu ra |
|---|---|---|
| 1 | Kiểm tra tập train/validation, fit tham chiếu CIELAB từ train | Reference mean/std, ID nguồn và hash cấu hình |
| 2 | Trích đặc trưng cho gốc, augmentation, Reinhard và kết hợp | Cache có cùng thứ tự sample ID |
| 3 | Chạy 300 support trial ở 1/5/10/20-shot | F1, sensitivity, specificity, AUROC, AUPRC |
| 4 | So sánh ghép cặp và phân hoạch development theo bệnh nhân | Chênh lệch F1, tỷ lệ trial cải thiện, kết quả selection/evaluation |
| 5 | Rà ca lỗi, kiểm thử và tạo hình minh họa | Báo cáo và ví dụ đổi màu từ ảnh thật |

## Thiết lập

Reinhard chuyển thống kê mean/std foreground của từng ảnh trong CIELAB về tham chiếu train. Tham chiếu là trung bình mean/std của 3.455 ảnh, với mỗi ảnh có trọng số bằng nhau. Nền có max RGB ≤15 được giữ nguyên. Tham số cố định trong `configs/stain_ablation.json`. Nguồn công thức nằm ở [implementation Reinhard](https://github.com/wanghao14/Stain_Normalization/blob/master/stainNorm_Reinhard.py).

Augmentation dùng ảnh gốc và ba view màu có seed theo ID ảnh, gồm brightness/contrast/saturation/hue. Trung bình embedding của các view rồi normalize để tạo một vector cho mỗi ảnh support. Query dùng một view. Đây là thử nghiệm augmentation support trên DINOv2 đóng băng. Số nhãn duy nhất giữ K ảnh mỗi lớp; tham chiếu màu dùng thêm 3.455 ảnh train không nhãn.

Cả bốn cấu hình dùng cosine nearest-prototype, ngưỡng0,5 và RGB aspect-pad224. Các nhánh DINOv2 SSL/LoRA/ProtoNet learned projection cần được kiểm tra riêng trước khi gán kết quả này cho chúng. C-NMC đã được chuẩn hóa stain từ nguồn nên lợi ích của bước chuẩn hóa bổ sung có thể khác với dữ liệu kính hiển vi mới.

## Chạy

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv23/bin/python scripts/run_stain_ablation.py
```

Cần dữ liệu đã chuẩn bị và DINOv2 revision pinned đã có trong cache. Môi trường chính có OpenCV qua Ultralytics. Runner khóa code/config/train/validation/support hashes trước khi tạo cache. Mỗi feature file được ghi tạm rồi đổi tên khi hoàn tất. Resume dùng cấu hình đã khóa và các artifact hoàn thành.

Giới hạn allocator16GiB, monitor riêng process ngắt tại20GB. Kết quả được lưu ở `runs/stain_ablation/`, báo cáo nhẹ `docs/STAIN_ABLATION_STATUS.md`, `output/reports/stain_ablation.json` và `output/figures/stain_ablation_*.png`.

Phân hoạch development tái dùng50 trial/8 bệnh nhân selection và250 trial/6 bệnh nhân evaluation từ validation đã từng xem. Chọn mode theo selection rồi ghi kết quả trên evaluation. Bảng toàn bộ validation được giữ để đối chiếu với baseline gốc. Tập test/AML được giữ ngoài lượt này. Độ lệch chuẩn theo support được báo riêng với phạm vi tổng quát hóa theo bệnh nhân.
