# Few-shot Learning for Blood Cell Analysis

Dự án nghiên cứu khả năng nhận diện tế bào máu khi chỉ có một ít ảnh được gán nhãn. YOLO và DE-ViT tìm vùng bạch cầu trong ảnh kính hiển vi. DINOv2 kết hợp với cosine prototype, classifier head, Prototypical Networks hoặc LoRA phân loại ảnh từng tế bào thành bình thường và bất thường.

Repo có pipeline dữ liệu, mã huấn luyện, cấu hình thí nghiệm, prototype có heatmap và các kết quả đã chạy. Các lượt few-shot dùng 1, 5, 10 và 20 ảnh có nhãn mỗi lớp. Chúng tôi cũng kiểm tra ảnh hưởng của thời gian train, lượng dữ liệu, tiền xử lý màu và học self-supervised trên ảnh máu.

## Bài toán

```text
Ảnh kính hiển vi → detector WBC → các vùng tế bào
Ảnh từng tế bào  → DINOv2 → bộ phân loại few-shot → nhãn và điểm dự đoán
```

BCCD cung cấp bounding box WBC. C-NMC cung cấp ảnh tế bào và nhãn B-ALL/normal. Hai bài toán được đánh giá với dữ liệu và chỉ số tương ứng. Pipeline ghép hai bước đã có minh họa chạy được. Đánh giá phát hiện tế bào ung thư end-to-end còn cần dữ liệu có cả bounding box và nhãn bệnh cho từng tế bào.

## Kết quả hiện tại

### Phân loại tế bào

Macro-F1 trung bình ± độ lệch chuẩn ở **20-shot**, qua **300 bộ support**. Mỗi bộ có 20 ảnh cho mỗi lớp. Các phương pháp dùng cùng support/query và ngưỡng quyết định 0,5.

| Tập đánh giá | DINOv2 + cosine prototype | Chỉ học classifier head | ProtoNet learned projection | LoRA + head |
|---|---:|---:|---:|---:|
| C-NMC test | 58,11 ± 5,05% | 61,26 ± 4,23% | 60,36 ± 4,68% | 61,24 ± 4,19% |
| AML stress test | 40,32 ± 8,14% | 39,36 ± 7,12% | 41,14 ± 8,93% | 40,81 ± 8,35% |

LoRA hiện có điểm gần classifier head. Khi chuyển sang AML, cả bốn phương pháp đều gặp khó khăn. AML thay đổi cả nguồn ảnh, dòng bệnh và loại tế bào đối chứng, nên chênh lệch này phản ánh đồng thời nhiều dạng domain shift.

![Kết quả classification](output/figures/final23_classification.png)

### Phát hiện WBC

BCCD test có **72 ảnh và 71 WBC box**. Few-shot detection lấy K ảnh chứa đúng K WBC box, với 5 bộ support ghép cặp.

| Cấu hình | Ảnh train mỗi lượt | AP50 | AP50–95 |
|---|---:|---:|---:|
| DE-ViT, prototype 20-shot | 20 | 48,98% | 27,39% |
| YOLO11n, checkpoint cuối epoch 15 | 20 | 61,87% | 32,67% |
| YOLO11n, train dài và chọn best-validation | 20 | **96,66%** | **71,39%** |
| YOLO11n, dùng đủ tập train | 205 | **98,48%** | **75,40%** |

Các hàng few-shot là trung bình 5 trial. Hàng dùng 205 ảnh là một seed, với 214 WBC box. Các nhánh train dài dùng tối đa 100 epoch và patience 20. Nhánh đủ dữ liệu dừng ở epoch 54, các trial 20 ảnh chạy 91–100 epoch.

Lịch train và cách chọn checkpoint đã cải thiện YOLO rõ rệt. Thí nghiệm này chưa tách riêng tác dụng của số epoch, learning-rate schedule, augmentation và checkpoint selection. Test BCCD đã được xem trước lượt cải tiến, nên số liệu mới được ghi là **đánh giá bổ sung**. Checkpoint được chọn bằng validation trước lượt đánh giá này.

![Ảnh hưởng của dữ liệu và lịch train](output/figures/improve23_comparison.png)

### Self-supervised learning với DINOv2

Backbone DINOv2-S/14 pretrained được học thêm trên **3.455 ảnh C-NMC train**, với nhãn bị loại khỏi training loader. Lượt chạy gồm 10 epoch, 540 optimizer update, full student backbone và EMA teacher. Objective gồm DINO cross-view CLS, iBOT-style masked patch và KoLeo, với cấu hình gọn cho một GPU.

| Backbone, frozen cosine prototype | Macro-F1 validation 20-shot |
|---|---:|
| DINOv2 gốc | **64,74%** |
| Teacher SSL epoch 5 | 62,98% |
| Teacher SSL epoch 10 | 63,12% |

Lượt SSL đã cập nhật trọng số và xuất checkpoint thành công. Đánh giá 300 bộ support trên validation cho thấy backbone gốc vẫn tốt hơn ở 20-shot. Kết quả này được giữ để phân tích giới hạn của domain adaptation. Recipe một GPU, kích thước head và cách masking được mô tả trong tài liệu SSL.

![Loss SSL và đánh giá validation](output/figures/ssl23_training_validation.png)

Các bảng đầy đủ theo mức shot nằm trong [classification](docs/FINAL23_STATUS.md), [detection](docs/DETECTION23_STATUS.md), [cải thiện YOLO](docs/IMPROVE23_STATUS.md) và [SSL](docs/SSL23_STATUS.md). [Bản tổng hợp thực nghiệm](docs/EXPERIMENT_SUMMARY.md) ghi kết quả ở thời điểm kết thúc lượt đánh giá đầu tiên. Bảng YOLO phía trên sử dụng lượt cải tiến mới hơn.

## Dữ liệu

| Dataset | Vai trò | Train | Validation | Test / external |
|---|---|---:|---:|---:|
| C-NMC 2019 | Phân loại ảnh tế bào | 3.455 | 3.554 | 3.548 |
| BCCD | Phát hiện WBC | 205 | 87 | 72 |
| AML-Cytomorphology | Stress test khác nguồn và dòng bệnh | — | — | 7.205 |

C-NMC dùng `training_data/fold_0`, `fold_1`, `fold_2` lần lượt làm train, validation và test nội bộ sau kiểm tra trùng ảnh. Những partition challenge test của C-NMC được loại khỏi giao thức này. Nhãn dùng trong classification là `hem → 0`, `all → 1`. AML dùng `LYT → 0`, `MYO → 1`.

- [C-NMC 2019 tại TCIA](https://doi.org/10.7937/tcia.2019.dc64i46r) · [bản tải Kaggle](https://www.kaggle.com/datasets/andrewmvd/leukemia-classification)
- [AML tại TCIA](https://doi.org/10.7937/tcia.2019.36f5o9ld) · [bản tải Kaggle](https://www.kaggle.com/datasets/umarsani1605/aml-cytomorphology-2)
- [BCCD Dataset](https://github.com/Shenggan/BCCD_Dataset)

Nguồn, phiên bản, license, trích dẫn và các loại ảnh bị loại được ghi trong [dataset catalog](docs/DATASET_CATALOG.json). Repo giữ mã và cấu hình tạo manifest. Ảnh gốc, archive, feature cache, checkpoint và thư mục `runs/` nằm ngoài Git.

## Giao thức thực nghiệm

- Split C-NMC kiểm tra độc lập bệnh nhân. Exact pixel duplicates được xử lý theo quy tắc ưu tiên cố định. dHash dùng để rà soát ảnh gần giống.
- Support lấy từ train, không lặp ảnh trong episode và lồng nhau giữa các mức shot. Classification lấy mẫu vòng theo bệnh nhân để giảm tập trung vào một người.
- Classification dùng 300 trial ở mỗi mức shot, báo cáo macro-F1, sensitivity, specificity, AUROC và AUPRC. CI bootstrap bệnh nhân C-NMC có điều kiện theo support trial 0 được lưu riêng.
- Detection hiện chạy 5 trial mỗi mức shot. YOLO và DE-ViT ghép cặp ngân sách nhãn đích, support IDs và query IDs. Pretraining và kiến trúc của hai model khác nhau.
- AP dùng pycocotools COCO bbox, tối đa 50 box/ảnh với score floor 0,01. Chẩn đoán TP/FP/FN dùng confidence 0,25 và IoU 0,5.
- Mean/SD qua trial mô tả độ nhạy với support. Query lặp giữa các trial có chung nguồn quan sát. BCCD/AML thiếu mapping bệnh nhân để tính CI theo bệnh nhân.
- SSL chỉ học từ ảnh C-NMC train. Nhãn được dùng ở bước đánh giá downstream sau training. Ngân sách 3.455 ảnh không nhãn được khai báo thêm khi so sánh backbone.

Chi tiết nằm trong [giao thức dữ liệu](docs/DATA_PROTOCOL.md) và [giao thức detection](configs/detection_protocol.json).

## Cài đặt

Các runner huấn luyện được phát triển trên Linux với NVIDIA GPU. Bước chuẩn bị dữ liệu chạy được trên CPU. Môi trường chính đã dùng Python 3.13, PyTorch 2.14.0 + CUDA 13.0, TorchVision 0.29.0, Transformers 5.21.1, Ultralytics 8.4.192, NumPy 2.5.3 và Pillow 12.3.0. DE-ViT cần biên dịch extension C++.

```bash
git clone https://github.com/ducthinhh1002/yolo_fewshot.git
cd yolo_fewshot
python3 -m venv .venv
source .venv/bin/activate

# Cài cặp torch/torchvision phù hợp CUDA trước theo pytorch.org.
python -m pip install -r requirements-models.txt
python -m pip install transformers==5.21.1 ultralytics==8.4.192 numpy==2.5.3 Pillow==12.3.0 matplotlib
```

Requirements cho phép một khoảng phiên bản. Các phiên bản cụ thể phía trên mô tả môi trường đã chạy. Khác phiên bản có thể làm thay đổi preprocessing hoặc API, vì vậy cần kiểm tra lại khi tái lập.

### Chuẩn bị dữ liệu

```bash
python scripts/download_data.py --datasets cnmc aml bccd
python scripts/prepare_data.py
python scripts/run_smoke.py --config configs/baseline.json --stage audit
```

Nếu endpoint Kaggle trả 404 hoặc yêu cầu đăng nhập, tải đúng phiên bản ghi trong catalog, đặt archive thành `data/downloads/cnmc.zip`, `aml.zip`, `bccd.zip`, rồi chạy lại downloader để giải nén và ghi provenance. Downloader có thêm `--resolved-sources` nhận JSON chứa URL tải tạm thời.

Pipeline tạo `data/manifests/`, `data/splits/`, `data/episodes/`, YOLO labels trong `data/processed/` và checksum lock trong `data/provenance/`. Kiểm tra số ảnh và cảnh báo trước khi train. Cờ `--update-lock` dùng khi chủ động thay giao thức và cần tạo lại lock.

### Baseline và các phương pháp classification

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_baseline.py --stage features
CUDA_VISIBLE_DEVICES=0 python scripts/run_baseline.py --stage prototype

# Cache prefix dùng chung, rồi đánh giá 300 trial trên validation.
CUDA_VISIBLE_DEVICES=0 python scripts/run_adaptation.py --config configs/adaptation.json --stage cache
CUDA_VISIBLE_DEVICES=0 python scripts/run_adaptation.py --config configs/week21_classification.json --stage experiment
```

`configs/week21_classification.json` tái dùng prefix cache ở `runs/adaptation_v1/` và baseline features ở `runs/baseline_v1/`. Feature cache phải tương ứng cùng backbone, preprocessing, split và thứ tự sample ID.

LoRA rank 4 tác động Q/V của attention block cuối, cùng cosine classifier head. ProtoNet là residual projection học theo episode trên backbone đóng băng. Ở 1-shot, phần học metric dùng hai view của cùng ảnh support. Nhánh head-only giúp kiểm tra lợi ích của head so với adapter.

### Classification held-out

Các runner giai đoạn sau gọi `.venv23/bin/python` và `.venv-devit23/bin/python` bằng đường dẫn tương đối. Trên Linux, có thể tạo alias cho môi trường `.venv` ở trên.

```bash
ln -s .venv .venv23
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python scripts/run_final23.py
```

Runner kiểm tra checksum archive/ảnh, khóa config và tạo cache train/query. Nó tái tạo bốn phương pháp từ pretrained DINOv2 với cùng support và báo cáo riêng C-NMC test/AML. Một số artifact nội bộ giữ tên `val` hoặc `validation_scores.npz` từ runner dùng chung. `config.query_manifest`, sample IDs và báo cáo cuối xác định tập query thực tế.

### DE-ViT và detection

```bash
# Tạo môi trường DE-ViT và cài torch/torchvision CUDA phù hợp.
python3 -m venv .venv-devit
.venv-devit/bin/python -m pip install -r requirements-models.txt
bash scripts/setup_devit.sh
ln -s .venv-devit .venv-devit23

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python scripts/run_detection23.py
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python scripts/run_improve23.py
```

DE-ViT dùng upstream commit đã pin, checkpoint tác giả, RPN và COCO reference prototypes. Setup biên dịch extension phụ trên CPU. ROIAlign/NMS thông thường dùng TorchVision CUDA. Các bản vá API được lưu trong `runs/devit_smoke/compat.patch`.

`run_detection23.py` tạo lại YOLO labels và khóa protocol. Nhánh train dài cần labels cùng checkpoint epoch 15 từ lượt detection trước để tạo bảng so sánh. Nếu chỉ cần baseline đủ nhãn, chạy `python scripts/run_baseline.py --stage detector` sau khi chuẩn bị dữ liệu.

### Self-supervised learning

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python scripts/run_ssl23.py
```

Runner tạo manifest loại nhãn, chạy một bước thử có backward, train 10 epoch rồi đánh giá frozen prototype trên validation. Teacher checkpoint ở `runs/ssl23/teacher_epoch5/` và `teacher_epoch10/`, nạp bằng `AutoModel.from_pretrained`. `training.pt` chứa student, teacher, optimizer và RNG để resume cuối epoch.

### Kiểm thử và chạy lại

```bash
python -m unittest discover -s tests -v
```

Test phụ thuộc dữ liệu hoặc kết quả sẽ skip nếu artifact chưa có. Các lượt đã chạy kiểm tra support/query, ngân sách nhãn, cache parity, checkpoint, gradient, box matching và bộ nhớ. Số test khả dụng trên checkout mới phụ thuộc dữ liệu và các lượt experiment đã tạo.

Các runner giữ output trong `runs/` và tái dùng artifact của những giai đoạn đã xong. Khi resume, giữ cùng config và dữ liệu của lượt đó. Với thí nghiệm mới, dùng output riêng để tránh trộn cache/checkpoint.

## Cấu trúc repo

```text
bloodcells/          Bộ đọc dữ liệu, LoRA, projection, loss và augmentation SSL
configs/             Giao thức và cấu hình thí nghiệm
scripts/             Chuẩn bị dữ liệu, train, evaluate và report
tests/               Kiểm tra thuật toán, dữ liệu và artifact thực nghiệm
docs/                Phương pháp, hướng dẫn chạy và kết quả chi tiết
output/figures/      Biểu đồ và ảnh minh họa đã xuất
output/reports/      Kết quả JSON để đối chiếu số liệu
demo/                Giao diện prototype ảnh đơn và heatmap
requirements/        Proposal và mẫu báo cáo đề tài
```

Hậu tố `23`, `week21`, `week28` được giữ theo các lượt experiment để lệnh và artifact cũ còn khớp nhau. Bản JSON công khai lược bỏ metadata máy chạy và chuyển đường dẫn checkpoint/cache thành đường dẫn tương đối. Checksum nguồn dữ liệu/model/protocol được giữ để đối chiếu với lượt thực nghiệm gốc.

## Prototype và heatmap

Prototype hỗ trợ ảnh một tế bào, ảnh nhiều tế bào, nhãn, điểm dự đoán và heatmap Input×Gradient. Nó dùng checkpoint trial 0, 20-shot của lượt classification validation cùng detector baseline đủ nhãn. Cần có các artifact đó trước khi khởi động.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve_demo.py --port 7860
```

Mở `http://127.0.0.1:7860` trên máy chạy ứng dụng. Heatmap thể hiện độ nhạy của logit dự đoán với pixel đầu vào. Điểm dự đoán chưa được hiệu chuẩn cho sử dụng lâm sàng. Dự án phục vụ nghiên cứu hỗ trợ sàng lọc.

## Công việc còn tiếp tục

Detection đã cải thiện sau lượt train dài. Classification và chuyển nguồn còn nhiều hạn chế. Các phần còn lại gồm chuẩn hóa màu nhuộm cùng ablation augmentation, mở rộng số trial detection, phân tích SSL và hoàn thiện báo cáo kỹ thuật. Thí nghiệm tiếp theo cần ghi rõ khi sử dụng lại tập test đã xem.

## Nguồn phương pháp

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [Prototypical Networks](https://arxiv.org/abs/1703.05175)
- [DE-ViT](https://github.com/mlzxy/devit)

Trích dẫn và ghi chú license dữ liệu nằm trong [dataset catalog](docs/DATASET_CATALOG.json). Mỗi nguồn dữ liệu, mã upstream và pretrained model có điều kiện sử dụng riêng.
