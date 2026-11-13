# Cải thiện YOLO: đủ dữ liệu và huấn luyện lâu hơn

Lượt trước giới hạn mỗi trial ở20 ảnh support và15 epoch; không phải mô hình train toàn bộ dữ liệu. Lượt này tối đa100 epoch, early stopping patience20 và lấy checkpoint tốt nhất trên validation; không chọn bằng test.

## Validation — cơ sở chọn checkpoint

| Nhánh | Số ảnh train | AP50 | AP50–95 |
|---|---:|---:|---:|
| Few-shot cũ: cuối epoch15 | 20 | 63.03% | 34.38% |
| Few-shot mới: train lâu + best-val | 20 | 99.30% | 75.07% |
| Đủ dữ liệu: train lâu + best-val | 205 | 99.37% | 78.50% |

## Test — đánh giá bổ sung, tập đã từng xem

| Nhánh | AP50 | AP50–95 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| Few-shot cũ: cuối epoch15 | 61.87% | 32.67% | 33.2 | 32.6 | 37.8 |
| Few-shot mới: train lâu + best-val | 96.66% | 71.39% | 70.8 | 10.6 | 0.2 |
| Đủ dữ liệu: train lâu + best-val | 98.48% | 75.40% | 71.0 | 9.0 | 0.0 |

Few-shot cùng20 ảnh: thay lịch train và chọn best-validation làm AP50 validation thay đổi **+36.27 điểm phần trăm**. Chưa tách riêng tác dụng của số epoch và chọn checkpoint. Không dùng điểm test để chọn siêu tham số.

## Số epoch thực tế

| Nhánh | Epoch đã chạy | Giới hạn |
|---|---:|---:|
| full205 | 54 | 100 |
| few20_trial0 | 100 | 100 |
| few20_trial1 | 100 | 100 |
| few20_trial2 | 100 | 100 |
| few20_trial3 | 100 | 100 |
| few20_trial4 | 91 | 100 |

## Cách đọc kết quả

Few-shot là trung bình5 support trial; full205 chỉ một seed. SD và từng trial lưu trong JSON. Full205 có214 WBC box, khác ngân sách nhãn với few20 có20 box; không trộn hai nhánh để tuyên bố thắng few-shot. AP dùng COCO chung, score floor0,01/max50; TP/FP/FN dùng confidence0,25/IoU0,5 cố định.

Test BCCD đã được xem ở chặng trước nên kết quả test cải tiến được ghi là exploratory follow-up, không là test mù mới. Các cấu hình/checkpoint đều được khóa bằng validation trước khi đọc kết quả follow-up. Không dùng các kết quả này để kết luận về classification DINOv2/LoRA hoặc nhận diện tế bào ác tính.

## Kết luận thực hành

Đối chiếu nhánh đủ dữ liệu để biết chất lượng có thể đạt với toàn bộ205 ảnh train; dùng nhánh few20 để đánh giá giới hạn khi chỉ có20 nhãn. Không kết luận chỉ cần tăng epoch là mọi mô hình đều tốt hơn. Không chuyển demo.
