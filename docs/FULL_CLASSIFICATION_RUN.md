# Classification dùng toàn bộ tập train

Theo yêu cầu mới, các lượt học có giám sát tiếp theo mặc định sử dụng toàn bộ tập train đã chia. Lượt này dùng3.455 ảnh C-NMC train với đủ nhãn,3.554 validation và3.548 held-out test.

## Các nhánh

- Classifier head học linear head trên DINOv2 đóng băng, dùng đủ ảnh train và class-weighted cross-entropy.
- ProtoNet học residual projection384→256→384. Mỗi minibatch ảnh train làm query, support lấy32 ảnh mỗi lớp từ các ảnh train khác minibatch. Khi đánh giá, prototype tính trên toàn bộ train qua projection.
- LoRA học Q/V của bốn block cuối DINOv2, rank8/alpha16 và linear head. Các tham số gốc giữ đóng băng. LR adapter2e-4, head1e-3.

Cả ba nhánh dùng cùng Reinhard foreground CIELAB và tham chiếu fit từ C-NMC train. Mỗi ảnh train có4 view màu cố định theo seed/ID; mỗi epoch chọn một view cho mỗi ảnh. Query có một view chuẩn hóa, giữ aspect ratio và pad224. Mọi ảnh train phải được duyệt trong từng epoch.

Tối đa80 epoch, AdamW, cosine LR, weight decay0,01, patience15 theo macro-F1 validation ở ngưỡng0,5. Projection/head LR1e-3. Các thay đổi về ngân sách nhãn, lịch train, projection width và số block LoRA đều được ghi rõ khi so với few-shot cũ.

## Chạy

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv23/bin/python scripts/run_full_classification.py
```

Cần có dữ liệu đã chuẩn bị và `runs/stain_ablation/reference.json`. Cấu hình nằm trong `configs/full_classification.json`. Runner tạo cache float32 của đầu vào block thứ9 và embedding cuối từ ảnh đã tiền xử lý; reconstruction qua bốn block cuối phải khớp forward đầy đủ với sai số dưới1e-5. Cache train gồm4 view/ảnh, val/test1view, cần dung lượng trống khoảng9GB cho token và feature.

Chọn checkpoint của cả ba mô hình theo validation, khóa SHA256 trong `selection.lock.json`, rồi tạo cache và đánh giá test bổ sung. C-NMC test đã được xem ở các chặng trước nên bảng test mới được ghi là exploratory follow-up. Không điều chỉnh cấu hình theo test. Các nhánh mới không gộp train/validation/test thành cùng tập học.

Kết quả ở `runs/full_classification/`, báo cáo nhẹ `docs/FULL_CLASSIFICATION_STATUS.md`, JSON `output/reports/full_classification.json` và biểu đồ `output/figures/full_classification.png`. Checkpoint `best.pt` của từng nhánh kèm config/epoch/metric và adapter hoặc projection tương ứng. Phép so sánh cosine prototype dùng đủ train được tính thêm làm baseline.

Giới hạn allocator16GiB và giám sát riêng PID ở20GB. Kết quả báo cáo một seed mỗi phương pháp. Mỗi epoch ghi số ảnh thực tế, loss, macro-F1, sensitivity/specificity, AUROC/AUPRC và thời gian. Nếu chạy bị ngắt, artifact hoàn thành được tái dùng; nhánh chưa hoàn thành train lại từ seed ban đầu trên cache đã tạo.

AP của YOLO trong BCCD đo phát hiện WBC. Macro-F1 trong C-NMC đo phân loại tế bào bình thường/bất thường. Mỗi bảng ghi đúng metric, tập dữ liệu và ngân sách nhãn của nó.
