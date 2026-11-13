# Huấn luyện bổ sung self-supervised DINOv2 trên ảnh máu

Đã cập nhật toàn bộ backbone student DINOv2-S/14 từ checkpoint pretrained bằng3.455 ảnh C-NMC train,10 epoch. Nhãn bị loại khỏi manifest riêng của training loader; không dùng validation/test/AML để huấn luyện. Đây là continued domain SSL, không phải train từ random initialization.

## Phương pháp

DINO cross-view CLS giữa2 global crop224 và4 local crop98; iBOT-style dự đoán patch bị che40% từ teacher không che; KoLeo giữ đa dạng embedding. Teacher cập nhật EMA, không nhận gradient. BF16, microbatch32, tích lũy2 bước (effective batch64, nhóm cuối nhỏ hơn), AdamW; LR backbone1e-5 và head5e-4 với warmup/cosine. Head2048 prototypes, masking token ngẫu nhiên và thiết lập một GPU khác recipe gốc. Không gọi đây là tái lập đầy đủ DINOv2 large-scale.

Khởi tạo từ model/revision đã pin trong config; foreground crop và color augmentation chỉ dùng khi training, không dùng nhãn hoặc bbox. Inference giữ RGB aspect-pad224 như baseline để so sánh đặc trưng.

## Đánh giá validation — cosine nearest-prototype đóng băng

Cùng300 support trial ở1/5/10/20-shot, cùng3.554 query validation. Nhãn train/validation chỉ được đọc trong giai đoạn đánh giá này sau SSL, không đi vào objective huấn luyện. Đây chưa phải chạy lại LoRA/ProtoNet learned projection trên backbone mới.

| Backbone | 1-shot macro-F1 | 5-shot | 10-shot | 20-shot |
|---|---:|---:|---:|---:|
| original | 47.23 ± 13.98% | 56.03 ± 11.47% | 60.56 ± 10.34% | 64.74 ± 7.97% |
| ssl_epoch5 | 48.04 ± 13.54% | 55.67 ± 11.69% | 59.36 ± 10.72% | 62.98 ± 8.30% |
| ssl_epoch10 | 48.17 ± 13.13% | 55.75 ± 11.45% | 59.49 ± 10.43% | 63.12 ± 8.16% |

Ứng viên chọn bằng20-shot validation, gồm cả baseline gốc: **original**. Nếu checkpoint SSL không tốt hơn thì giữ baseline gốc; không tuyên bố huấn luyện SSL chắc chắn làm tăng F1.

## Bằng chứng training

Số optimizer update: 540; tham số backbone trainable: 22056576; thay đổi tham số backbone được kiểm tra khác0. Mỗi epoch đã đi qua đủ3.455 sample ID. Theo dõi entropy teacher, độ lệch chuẩn embedding và effective rank sau training để phát hiện collapse.

## Đầu ra và giới hạn

Checkpoint teacher tương thích Hugging Face: `runs/ssl23/teacher_epoch5/` và `teacher_epoch10/`. `training.pt` chứa student/teacher/head/optimizer/RNG để resume. Checkpoint/mã/config/data hash và log bộ nhớ giữ trên .23. Không chạy GPU local/môi trường thực nghiệm. Không đưa weights/data lên Git.

Unlabeled budget bổ sung3.455 ảnh phải được khai báo khi so sánh với backbone chưa domain-adapt. Không dùng test/external để chọn checkpoint hoặc thích nghi target. Khi so sánh LoRA/ProtoNet tiếp theo phải dùng cùng backbone SSL và cùng support/query để tránh quy lợi ích không đúng cho riêng phương pháp thích nghi. Validation đã từng được xem ở các chặng trước, đây là đánh giá phát triển.

Nguồn phương pháp: [DINOv2 chính thức](https://github.com/facebookresearch/dinov2), [SSL architecture/objectives](https://github.com/facebookresearch/dinov2/blob/main/dinov2/train/ssl_meta_arch.py).


## Kết luận định lượng

SSL tốt nhất ở20-shot: ssl_epoch10, macro-F1 63.12%; gốc 64.74%, chênh lệch -1.63 điểm phần trăm. Huấn luyện không nhãn đã chạy thật nhưng chưa cho thấy lợi ích phân loại trong phép thử này. Không tự thay backbone chính nếu baseline gốc thắng. Độ đa dạng/rank embedding tăng không đủ để chứng minh khả năng tách lớp tốt hơn.
