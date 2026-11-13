# Continued self-supervised learning DINOv2 trên ảnh máu

Chạy trên .23, GPU vật lý1, process `VLLM:Engine`, allocator cap16GiB và monitor riêng PID20GB. Dùng pretrained DINOv2-S/14 revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, cập nhật toàn bộ backbone student bằng ảnh máu không nhãn. Không gọi là huấn luyện từ đầu hoặc tái lập recipe large-scale gốc.

## Ngân sách và bảo vệ tập chia

Chỉ3.455 ảnh retained thuộc C-NMC train. Manifest riêng `runs/ssl23/unlabeled_train.json` chỉ có `sample_id`, `path`, `sha256`; loader từ chối mọi khóa khác, bao gồm nhãn. Không cân bằng lớp bằng nhãn, không dùng C-NMC validation/test hoặc AML/BCCD để học SSL. CSV train có nhãn ở nguồn, nhưng bị chiếu xuống manifest không nhãn trước khi training. Kiểm tra hash từng ảnh và hash code/config/manifest trước khi chạy. Khi báo cáo few-shot phải khai báo thêm ngân sách3.455 ảnh không nhãn này.

## Recipe một GPU

- Full student backbone trainable; teacher không gradient, EMA momentum0,996→1.
- DINO CLS: hai global view224, bốn local view98; cross-view teacher/student, centering và sharpening.
- iBOT-style: student che40% patch, dự đoán phân phối teacher không che trên cùng patch. Mask token ngẫu nhiên, khác block mask của recipe gốc.
- KoLeo nearest-neighbor repulsion giữa các ảnh khác nhau trong từng global view. Không ghép hai crop cùng ảnh vào pool repulsion.
- Head2048 prototypes, hidden1024, bottleneck256; smaller head/batch/crop budget so với bản gốc.
- BF16, microbatch32, accumulation2, effective batch64 (nhóm cuối có thể nhỏ hơn);10 epoch, AdamW, LR backbone1e-5/head5e-4, warmup một epoch/cosine; prototypes head cố định epoch đầu.
- Foreground crop bằng ngưỡng pixel bỏ nền đen và margin10%, random crop/flip/color jitter/grayscale/blur; không dùng bbox/nhãn để augmentation.

Preflight một bước forward/backward xác nhận student backbone đổi trọng số và teacher không nhận gradient. Theo dõi loss thành phần, entropy teacher, diversity embedding. Feature std dưới0,001 hoặc loss/gradient không hữu hạn sẽ dừng; các chỉ số này không đủ để kết luận không có mọi dạng collapse, nên còn đánh giá downstream và effective rank.

## Chạy và resume

```bash
cd /path/to/yolo_fewshot
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 .venv23/bin/python scripts/run_ssl23.py
```

`training.pt` lưu student/teacher/head/optimizer, center, RNG và trạng thái shuffle ở cuối epoch. Resume đúng config/code/hash đã khóa; không trộn cache của backbone cũ. Teacher checkpoint epoch5/10 xuất dạng Hugging Face (`config.json`, `model.safetensors`, processor) để dùng lại qua `AutoModel.from_pretrained`.

Sau SSL, script riêng đọc nhãn chỉ để đánh giá frozen cosine nearest-prototype trên train support và3.554 validation query,300 trial×4 mức shot. So sánh original/teacher5/teacher10 bằng cùng RGB pad224 gốc. Không dùng test/AML để chọn checkpoint. Chọn bằng20-shot validation và cho phép baseline gốc thắng nếu SSL không cải thiện. Không tuyên bố đã chạy lại LoRA/ProtoNet learned projection chỉ từ phép đánh giá frozen prototype này.

Khi tích hợp vào các nhánh tiếp theo phải cùng backbone SSL, support/query và ngân sách ảnh không nhãn; tạo feature/prefix cache mới. Đầu ra: `docs/SSL23_STATUS.md`, `output/reports/ssl23_server.json`, `output/figures/ssl23_training_validation.png`; model và optimizer giữ trên server, không đưa vào Git. Không chuyển demo.

Nguồn: [DINOv2 chính thức](https://github.com/facebookresearch/dinov2), [SSL teacher/student, DINO/iBOT/KoLeo](https://github.com/facebookresearch/dinov2/blob/main/dinov2/train/ssl_meta_arch.py), [CLS centering](https://github.com/facebookresearch/dinov2/blob/main/dinov2/loss/dino_clstoken_loss.py). Cài đặt này độc lập trên Hugging Face/SDPA một GPU; không sao chép FSDP/xFormers training stack nhiều GPU.
