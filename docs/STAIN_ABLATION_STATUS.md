# Đối chứng stain normalization và color augmentation

Đã hoàn thành bốn cấu hình trên C-NMC validation với cùng 300 support trial và 1/5/10/20-shot. Backbone là DINOv2 pretrained đóng băng, classifier là cosine nearest-prototype, ngưỡng 0,5.

## Macro-F1 validation trung bình ± SD

| Cấu hình | 1-shot | 5-shot | 10-shot | 20-shot |
|---|---:|---:|---:|---:|
| Ảnh gốc | 47.23 ± 13.98% | 56.03 ± 11.47% | 60.56 ± 10.34% | 64.74 ± 7.96% |
| + Color augmentation | 47.21 ± 14.02% | 56.22 ± 11.58% | 60.83 ± 10.30% | 65.15 ± 7.94% |
| + Reinhard | 47.59 ± 13.84% | 56.17 ± 11.61% | 61.05 ± 10.56% | 65.23 ± 8.07% |
| + Reinhard và augmentation | 47.69 ± 13.91% | 56.39 ± 11.66% | 61.32 ± 10.51% | 65.53 ± 8.06% |

## Đối chiếu trên cùng support ở 20-shot

| Cấu hình | Chênh F1 với ảnh gốc (điểm %) | Tỷ lệ trial tăng F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| Ảnh gốc | +0.00 | 0.0% | 62.08% | 74.21% |
| + Color augmentation | +0.40 | 66.7% | 62.44% | 74.66% |
| + Reinhard | +0.48 | 66.7% | 63.41% | 73.39% |
| + Reinhard và augmentation | +0.79 | 71.7% | 63.91% | 73.35% |

## Kiểm tra chuyển giao trong validation

Tái dùng phân hoạch development theo bệnh nhân của lượt trước. Chọn chế độ trên 50 trial đầu và 8 bệnh nhân selection; đo lại trên 250 trial và 6 bệnh nhân còn lại. Cả hai nhóm đều thuộc validation đã từng được xem. Các bảng trên dùng toàn bộ validation, bảng dưới dùng phân hoạch development.

| Cấu hình, 20-shot | F1 selection | F1 evaluation |
|---|---:|---:|
| Ảnh gốc | 64.37% | 60.66% |
| + Color augmentation | 64.93% | 60.76% |
| + Reinhard | 64.85% | 60.55% |
| + Reinhard và augmentation | 65.32% | 60.72% |

Chế độ chọn bằng nhóm selection ở 20-shot là **+ Reinhard và augmentation**. Trên nhóm evaluation, F1 của chế độ đó đạt 60.72%, chênh +0.05 điểm phần trăm với ảnh gốc.

## Cách thực hiện

Reinhard chuyển ảnh sang CIELAB, chuẩn hóa mean/std foreground theo tham chiếu fit từ 3.455 ảnh train. Các ảnh có trọng số bằng nhau khi fit tham chiếu. Nền có max RGB ≤15 được giữ nguyên. Nhãn không tham gia fit tham chiếu. Query chỉ dùng thống kê của chính ảnh đó và tham chiếu train cố định.

Color augmentation tạo ảnh gốc và ba view với brightness/contrast/saturation/hue ngẫu nhiên có seed theo sample ID. Trung bình các embedding chuẩn hóa rồi normalize lại tạo một vector support cho mỗi ảnh. Số ảnh có nhãn duy nhất vẫn là K mỗi lớp. Query dùng một view. Đây là augmentation ở bước tạo biểu diễn support với backbone đóng băng.

Ở cấu hình kết hợp, Reinhard được áp dụng trước augmentation. Ngân sách tham chiếu màu dùng thêm 3.455 ảnh train không nhãn, ngoài K nhãn của mỗi episode. Mọi cấu hình dùng cùng RGB aspect-pad224 khi đưa vào DINOv2.

## Giới hạn và phần tiếp theo

C-NMC đã qua xử lý stain ở nguồn nên lợi ích chuẩn hóa bổ sung có thể hạn chế. Reinhard là phép chuyển thống kê màu; kết quả trên dữ liệu này chưa xác nhận hiệu quả cho mọi loại thuốc nhuộm hoặc kính hiển vi. SD thể hiện đổi support trên query lặp, CI bệnh nhân chưa được tính cho chặng này.

Phép thử dùng validation phát triển. Test và AML chưa được đọc trong lượt này. Cấu hình SSL, LoRA và ProtoNet learned projection chưa chạy lại cùng phép đổi màu. Chặng tiếp theo có thể kiểm tra cấu hình ứng viên với head-only/ProtoNet/LoRA trên cùng support trước khi cập nhật mô hình chính.

Tham khảo công thức chuyển mean/std trong [Reinhard implementation](https://github.com/wanghao14/Stain_Normalization/blob/master/stainNorm_Reinhard.py). Mã trong repo bổ sung foreground mask và tham chiếu nhiều ảnh train.
