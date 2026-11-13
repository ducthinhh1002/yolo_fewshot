# Chuyển sang môi trường thực nghiệm và đánh giá classification


môi trường thực nghiệm trả403 khi kết nối nên checkpoint/cache cũ không truy cập được. Chuyển archive public đã tải từ local, kiểm tra SHA256 archive và từng ảnh theo manifest. Tái tạo mô hình từ pinned DINOv2 và seed/cấu hình tuần21. Không tuyên bố numerical parity với checkpoint cũ. Giữ nguyên dữ liệu train/val/test, không tải hay chọn dataset mới để cải thiện điểm test.

Chặng tiếp: khóa cấu hình, đánh giá C-NMC test và AML, 300 support trial ở1/5/10/20-shot cho baseline/head-only/ProtoNet/LoRA. RGB pad224, threshold0,5, rank4 Q/V last block, các bước/LR giữ nguyên. Không ghép cải thiện màu/ngưỡng tuần28 vào primary comparison. Tập query được ghép để tăng hiệu quả inference; báo cáo cuối phải tách dataset, không diễn giải điểm gộp trong artifact nội bộ của runner. AML khác nguồn và dòng bệnh nên là stress test.

```bash
cd /path/to/yolo_fewshot
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 .venv23/bin/python scripts/run_final23.py
```

Hash cấu hình/mã/split/support được khóa trước trích đặc trưng query trong `runs/final23/protocol.lock.json`. Không thay đổi file đã khóa để resume sau khi xem test. Cache lastblock float32, querybatch256 chỉ để giảm overhead inference; allocator cap16GiB, monitor riêng PID20GB, tên process `VLLM:Engine`. Training chỉ dùng support train; không dùng nhãn target để cập nhật model. Kết quả từng dataset được tổng hợp riêng, có CI bệnh nhân C-NMC điều kiện theo support trial0; AML không có patient mapping.

Đây là chặng classification; final detection/DE-ViT trên .23 và demo đồng bộ checkpoint mới còn là công việc kế tiếp. Không coi toàn bộ đồ án đã hoàn thành.
