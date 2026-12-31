# Classification với toàn bộ tập train

Các lượt học có giám sát từ chặng này dùng toàn bộ ảnh train theo yêu cầu. Lượt hiện tại dùng 3.455 ảnh C-NMC train, 3.554 validation và 3.548 ảnh test held-out. Tập train chứa cả hai lớp, mỗi epoch đi qua đủ mọi ảnh.

## Kết quả

| Phương pháp | Macro-F1 validation | Macro-F1 test bổ sung | Sensitivity test | Specificity test |
|---|---:|---:|---:|---:|
| Cosine prototype, đủ train | 77.89% | 63.71% | 77.94% | 49.40% |
| Classifier head | 83.92% | 71.30% | 85.84% | 55.36% |
| ProtoNet projection | 83.69% | 69.53% | 86.20% | 51.15% |
| LoRA 4 block cuối + head | 85.25% | 76.14% | 93.65% | 54.63% |

## Huấn luyện

Reinhard dùng tham chiếu fit từ ảnh train của lượt ablation. Mỗi ảnh train có bốn view màu, gồm gốc sau chuẩn hóa và ba view augmentation cố định theo sample ID. Mỗi epoch chọn một view ngẫu nhiên cho từng ảnh. Query dùng một view chuẩn hóa. DINOv2 khởi tạo pretrained revision đã pin.

Classifier head học trên embedding đóng băng. ProtoNet học residual projection384→256→384 với cross-entropy có trọng số lớp; từng minibatch làm query, support lấy từ các ảnh train khác với32 ảnh mỗi lớp. Mọi ảnh train xuất hiện làm query mỗi epoch. Khi đánh giá, prototype được tính từ toàn bộ ảnh train qua projection đã học.

LoRA rank8, alpha16, Q/V ở bốn block cuối, cùng linear classifier head. Prefix tám block đầu và các tham số gốc được đóng băng. Cache prefix float32 kiểm tra forward parity trước khi dùng. Đây là cấu hình thích nghi mạnh hơn rank4/1block của các lượt few-shot trước.

Các nhánh dùng class-weighted cross-entropy, AdamW, cosine LR schedule, tối đa80 epoch và patience15. Checkpoint chọn bằng macro-F1 validation ở ngưỡng0,5, sau đó khóa hash cả ba checkpoint trước khi trích đặc trưng và đánh giá test bổ sung.

| Phương pháp | Epoch đã chạy | Epoch chọn | Số ảnh train/epoch |
|---|---:|---:|---:|
| Classifier head | 62 | 47 | 3455 |
| ProtoNet projection | 16 | 1 | 3455 |
| LoRA 4 block cuối + head | 18 | 3 | 3455 |

## Phạm vi số liệu

Kết quả này là full-supervised classification, một seed cho mỗi phương pháp. Các bảng few-shot cũ giữ lại để mô tả ảnh hưởng của ngân sách nhãn. Không gán mức chênh lệch chỉ cho tiền xử lý màu vì lượt này đồng thời tăng dữ liệu có nhãn, thời gian train và số block LoRA.

AP50 hơn90% ở các lượt YOLO là metric phát hiện WBC. Bảng hiện tại đo macro-F1 phân loại ảnh tế bào. BCCD và C-NMC khác bài toán và dữ liệu. C-NMC test đã từng được xem ở các lượt trước, nên đánh giá mới được ghi là follow-up exploratory. Validation là cơ sở chọn checkpoint.

Checkpoint nằm trong `runs/full_classification/{head_only,protonet,lora}/best.pt`. Toàn bộ feature/prefix cache và trọng số giữ ngoài Git. Báo cáo JSON có confusion matrix, AUROC/AUPRC, checkpoint hashes và số liệu bộ nhớ của từng bước.

Checkpoint LoRA đã được nạp lại vào model đầy đủ và dự đoán từ 3 ảnh validation gốc. Sai số lớn nhất so với dự đoán cached pipeline là 0.00000000. Adapter B có 24576 phần tử khác0.
