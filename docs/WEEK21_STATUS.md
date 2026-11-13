# Kết quả mốc 21–27/11

Đã hoàn thành vòng phát triển: classification mở rộng 300 trial/phương pháp; detection 4 mức shot trên toàn bộ validation; demo ảnh đơn/ảnh nhiều tế bào với heatmap, và kiểm thử đầu ra. **Chưa dùng tập test hoặc AML để tuning/đánh giá mô hình trong mốc này.**

## Classification — macro-F1 validation mean ± SD

Cùng 300 trial support train, cùng 3.554 query, cùng 1/5/10/20-shot. Không chọn một trial cao điểm để đại diện cho mô hình.

| Phương pháp | 1-shot | 5-shot | 10-shot | 20-shot |
|---|---:|---:|---:|---:|
| Baseline đóng băng | 47.23% ± 13.98 | 56.03% ± 11.47 | 60.56% ± 10.34 | 64.74% ± 7.97 |
| Chỉ học classifier head | 47.01% ± 13.79 | 57.55% ± 10.94 | 62.09% ± 9.06 | 66.08% ± 6.92 |
| ProtoNet learned projection | 47.22% ± 13.77 | 57.25% ± 11.25 | 61.96% ± 9.81 | 66.20% ± 7.59 |
| LoRA block cuối + head | 46.94% ± 13.81 | 57.70% ± 10.49 | 61.87% ± 8.62 | 65.55% ± 6.68 |

SD phản ánh support sampling, không là confidence interval bệnh nhân. Những cấu hình này chưa tuning search; ProtoNet học projection trên DINOv2 đóng băng, LoRA chỉ Q/V block cuối. 1-shot ProtoNet dùng hai view của cùng ảnh. Giữ head-only để tránh quy toàn bộ gain cho LoRA.

## Detection — cùng target annotation budget và query

Một support trial (trial 0), cùng K ảnh/box WBC từ BCCD train và toàn bộ 87 ảnh validation. Mỗi ảnh support có đúng một WBC box. Cả hai nhánh dùng pycocotools COCO bbox AP, score floor 0.01, max 50 detections/image. Khác external pretrained weights/RPN, không gọi là ngân sách pretraining bằng nhau.

| Shot | DE-ViT AP50 | DE-ViT AP50–95 | YOLO K-shot AP50 | YOLO K-shot AP50–95 |
|---|---:|---:|---:|---:|
| 1 | 28.24% | 14.20% | 0.47% | 0.09% |
| 5 | 39.88% | 19.86% | 8.27% | 3.37% |
| 10 | 42.67% | 21.54% | 54.89% | 24.69% |
| 20 | 44.61% | 22.23% | 78.18% | 51.82% |

YOLO K-shot huấn luyện 15 epoch/shot với generic pretrained initialization, chọn best trên validation. DE-ViT không target fine-tune, thay prototype WBC từ support. YOLO full supervision 205 ảnh thuộc baseline khác, không trộn vào bảng ngân sách K-shot này. Một support trial và validation còn nhỏ: chưa kết luận ưu thế tổng quát hoặc kết quả final benchmark.

## Lỗi và xử lý

- Đã kiểm tra baseline parity trên đủ 1.200 episode, tính nhất quán của nhãn và support/query.
- Đã kiểm tra forward từ checkpoint LoRA/ProtoNet với ảnh thật khớp score của pipeline cache; heatmap có gradient hữu hạn, khác zero.
- Không sửa nhãn theo hình thái hoặc tự xóa ảnh gần giống theo dHash.
- Phân tích ngưỡng confidence chung trên validation để mô tả trade-off FP/FN; chưa dùng threshold chọn từ validation để gọi là kết quả độc lập.
- devit: ngưỡng phát triển tốt nhất trong grid = 0.75, F1 gộp bốn mức shot = 0.414. Chi tiết sweep trong JSON; cùng ảnh query được lặp giữa các shot.
- yolo_matched: ngưỡng phát triển tốt nhất trong grid = 0.75, F1 gộp bốn mức shot = 0.413. Chi tiết sweep trong JSON; cùng ảnh query được lặp giữa các shot.

## Demo


```powershell
```

Sau đó truy cập **http://localhost:7860**. Dịch vụ chỉ bind loopback trên server, không public. Nếu dịch vụ đã tắt:

```bash
cd /path/to/yolo_fewshot
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/serve_demo.py
```

Demo dùng checkpoint trial 0, 20-shot đã định trước, không chọn trial có điểm cao. Có ảnh validation mẫu, upload ảnh, chọn classifier, chế độ cell/smear và heatmap absolute Input×Gradient của logit lớp dự đoán. Đây là độ nhạy của mô hình, không phải segmentation, bằng chứng nhân quả hoặc vùng tổn thương được xác nhận. Score chưa calibration. BCCD không có nhãn ung thư từng box nên chế độ smear chỉ chứng minh tích hợp.

## Tài nguyên và bằng chứng

Peak reserved PyTorch classification: 3.207 GiB; allocator cap 16 GiB.
- devit: peak nvidia-smi riêng PID ghi nhận 5612 MiB, 21 mẫu, vượt 20 GB: False.
- yolo_matched: peak nvidia-smi riêng PID ghi nhận 2120 MiB, 68 mẫu, vượt 20 GB: False.

môi trường thực nghiệm đủ dung lượng trong lượt chạy này; chưa cần server dự phòng. Không đưa private key/token, raw data, feature cache hoặc weights lên Git. Các kết quả cũ giữ nguyên; kết quả mới ở `runs/week21/`.

## Còn lại ở mốc sau

Ablation màu/stain, calibration/hyperparameter selection có protocol rõ ràng, mở rộng detection nhiều support trial, sau đó khóa cấu hình để đánh giá test/cross-source. Đồ án chưa hoàn thành chỉ vì đã hoàn thành mốc triển khai này.

## Giới hạn kiểm tra giao diện

Kiểm thử HTTP, inference, input lỗi và tính đúng của checkpoint/heatmap đã đạt. Computer Use dừng vì không xác định được URL Chrome đủ chắc chắn để kiểm tra chính sách, nên bố cục trình duyệt chưa được kiểm tra trực quan.
