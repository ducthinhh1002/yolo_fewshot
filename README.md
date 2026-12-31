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

### DE-ViT, độ tin cậy và heatmap (29/11/2026)

- DE-ViT chạy được trên Windows, không cần build C++. AP50 trên BCCD val khớp lượt server (20-shot: 44,60% so với 44,61%).
- Trong cùng bài phân loại hem/ALL, cùng support và cùng 200 ảnh query mỗi tập, 20-shot: DE-ViT 54,32% so với cosine 55,26% trên C-NMC test, và 52,42% so với 66,01% trên AML. DE-ViT không tốt hơn prototype trên DINOv2. [Chi tiết](docs/DEVIT_CLASSIFICATION_STATUS.md).
- Heatmap của demo đổi sang Integrated Gradients với mốc nền đen: 99,6% điểm nằm trong tế bào, so với 42,6% trước đây. LoRA có độ tin cậy sát thực tế trên test cũ (ECE 2,1%) nhưng quá tự tin trên bệnh nhân mới (ECE 10,5%). [Chi tiết](docs/DEMO_CONFIDENCE_HEATMAP.md).

### Giao thức v1.1 và test trên bệnh nhân mới (29/11/2026)

C-NMC preliminary test (1.820 ảnh, 27 bệnh nhân chưa từng dùng) được mở một lần sau khi khóa toàn bộ trọng số, hiệu chuẩn và ngưỡng bằng cross-validation theo bệnh nhân trên train+val.

| Cấu hình | Preliminary test (mới) | C-NMC test cũ | AML đã tách |
|---|---:|---:|---:|
| LoRA tuần trước | 59,92% | 75,97% | 69,57% |
| v1.1: LoRA xoay/lật 5 fold + SVM nhiều lớp | 52,29% | 78,99% | 61,70% |
| Chỉ dùng kích thước tế bào | 58,71% | 70,02% | 75,15% |

Cải tiến v1.1 chỉ tăng trên test cũ. Ở bệnh nhân mới, tế bào bình thường to gần bằng tế bào ALL (trung vị 16,0% so với 11,8% ảnh ở train), nên các mô hình dựa vào kích thước báo nhầm phần lớn tế bào bình thường. Khi có 20 ảnh AML có nhãn mỗi lớp, logistic regression trên đặc trưng DINOv2 đạt 88,26% trên phần AML còn lại (AML không có mã bệnh nhân nên con số có thể lạc quan). Chi tiết: [báo cáo v1.1](docs/V11_STATUS.md).


### Classification dùng toàn bộ train

Các lượt học có giám sát mới mặc định dùng toàn bộ tập train theo yêu cầu hiện tại. Lượt này huấn luyện trên **3.455 ảnh C-NMC train**, dùng Reinhard và color augmentation. Checkpoint được chọn bằng 3.554 ảnh validation rồi đánh giá bổ sung trên 3.548 ảnh test đã từng xem.

| Phương pháp | Macro-F1 validation | Macro-F1 test bổ sung |
|---|---:|---:|
| Cosine prototype, toàn bộ train | 77,89% | 63,71% |
| Classifier head | 83,92% | 71,30% |
| ProtoNet projection | 83,69% | 69,53% |
| LoRA bốn block cuối + head | **85,25%** | **76,14%** |

LoRA dùng rank8/alpha16 trên Q/V của bốn block cuối. ProtoNet học projection384→256→384 với support/query disjoint trong train, rồi tạo prototype từ toàn bộ train để đánh giá. Cả ba nhánh học có giám sát đều duyệt đủ ảnh train mỗi epoch. Lượt này dùng một seed mỗi phương pháp. Specificity test của LoRA còn54,63%, cho thấy lỗi báo bất thường ở ảnh bình thường còn nhiều.

![Kết quả classification dùng đủ train](output/figures/full_classification.png)

Hướng dẫn và cấu hình nằm trong [full classification](docs/FULL_CLASSIFICATION_RUN.md), kết quả đầy đủ trong [báo cáo](docs/FULL_CLASSIFICATION_STATUS.md). Lệnh chạy sau khi đã tạo tham chiếu màu là `CUDA_VISIBLE_DEVICES=0 .venv23/bin/python scripts/run_full_classification.py`.

### Khác nguồn với checkpoint full-data

> **Đính chính 22/11/2026:** bảng ngay dưới bị lỗi tiền xử lý (mask Reinhard phủ gần như cả ảnh AML). Khi tách tế bào trước, với Reinhard + aug: Head 71,64%, ProtoNet 73,28%, LoRA 69,57%. Đối chứng chỉ dùng kích thước tế bào đạt 76,31%, nên chưa thể kết luận model học được hình thái bệnh chuyển nguồn. Các bảng AML few-shot cũ cũng đưa ảnh chưa tách nền vào model. Xem [báo cáo đã sửa](docs/LOCAL_CROSSSOURCE_STATUS.md).

Các checkpoint full-data đã được đánh giá trực tiếp trên toàn bộ7.205 ảnh AML, gồm3.937 LYT và3.268 MYO, với ngưỡng0,5 và Reinhard tham chiếu C-NMC train.

| Phương pháp | Macro-F1 AML | Sensitivity | Specificity |
|---|---:|---:|---:|
| Classifier head | 35,89% | 0,52% | 99,95% |
| ProtoNet projection | 36,02% | 0,64% | 99,90% |
| LoRA + head | **59,16%** | **28,21%** | **96,90%** |

LoRA đạt kết quả cao hơn hai nhánh còn lại nhưng vẫn bỏ sót2.346/3.268 ảnh MYO ở ngưỡng đã định. Head-only/ProtoNet dự đoán phần lớn ảnh là bình thường. AML khác cả nguồn ảnh, dòng bệnh và loại tế bào đối chứng so với C-NMC, nên đây là stress test nhiều dạng domain shift. Model và ngưỡng được giữ theo giao thức nguồn.

[Báo cáo AML full-data](docs/FULL_AML_STATUS.md) có AUROC/AUPRC và ma trận nhầm lẫn. Lượt này dùng mask Reinhard phủ cả ảnh AML; đánh giá đã sửa nằm ở [LOCAL_CROSSSOURCE_FULL_STATUS](docs/LOCAL_CROSSSOURCE_FULL_STATUS.md) và chạy lại bằng `scripts/run_local_crosssource.py`.

### Phân loại tế bào qua các lượt few-shot trước đây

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

### Chuẩn hóa màu và augmentation

Đã hoàn thành đối chứng bốn cấu hình trên C-NMC validation, dùng cùng 300 bộ support và DINOv2 đóng băng. Tham chiếu Reinhard CIELAB được fit bằng 3.455 ảnh train. Augmentation gộp đặc trưng của ảnh gốc và ba view màu cho mỗi ảnh support.

| Cấu hình | Macro-F1 validation 20-shot |
|---|---:|
| Ảnh gốc | 64,74% |
| Color augmentation | 65,15% |
| Reinhard | 65,23% |
| Reinhard + augmentation | 65,53% |

Trên nhóm bệnh nhân development dành để đo lại, cấu hình kết hợp đạt 60,72%, so với 60,66% của ảnh gốc. Chênh lệch ở nhóm này nhỏ. Phép thử dùng frozen cosine prototype. Các nhánh LoRA và ProtoNet learned projection cần được đánh giá riêng với tiền xử lý mới.

Chi tiết cách fit tham chiếu, ngân sách ảnh không nhãn và phân hoạch bệnh nhân nằm trong [báo cáo ablation](docs/STAIN_ABLATION_STATUS.md). [Hướng dẫn chạy](docs/STAIN_ABLATION_RUN.md) dùng `scripts/run_stain_ablation.py` và cấu hình `configs/stain_ablation.json`.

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

Chạy demo trên máy bất kỳ có Git và Python 3.8 trở lên:

```bash
git clone https://github.com/ducthinhh1002/yolo_fewshot.git ; python yolo_fewshot/scripts/serve_web_demo.py
```

Chương trình tự mở trang http://127.0.0.1:7870. Không cần weight, GPU hay cài thêm gói nào. Trang tiếng Việt: `scripts/serve_local_demo.py` (http://127.0.0.1:7860). Hai trang có chung tuỳ chọn `--key`, `--port`, `--no-browser` và `--model-url`.

Trang demo chạy trên máy người dùng, còn mô hình chạy ở dịch vụ do chủ dự án kiểm soát (`space/app.py`). Khi bấm phân tích, trang gửi ảnh tới dịch vụ và hiển thị kết quả trả về; ảnh không được lưu. Weight không nằm trong repo này và không được phát hành. Tắt dịch vụ hoặc đổi khoá là demo ở máy khác ngừng chạy.

Ở trang tiếng Anh, thêm `?example=cnmc-all`, `cnmc-normal`, `aml-lyt`, `aml-myo` hoặc `bccd-smear` vào URL để tự phân tích ví dụ đó khi mở trang.

Dành cho chủ dự án, dịch vụ mô hình có thể đặt ở:

- **Máy chủ riêng** (cách đang dùng): `python space/deploy.py --dry-run <thư mục>` gom mã, build bằng `Dockerfile` trong đó, gắn thư mục weight vào `/weights` với `MODEL_REPO=`, `WEIGHTS_DIR=/weights`, `DEMO_KEY`, và `THREADS` để giới hạn CPU.
- **Hugging Face Space** (Docker): `space/deploy.py` đưa mã lên, Space tải weight lúc khởi động bằng secret `HF_TOKEN`.
- **Máy cá nhân có weight**, qua một đường hầm:

```powershell
$env:DEMO_KEY="<khoá tự đặt>"; $env:MODEL_REPO=""; $env:WEIGHTS_DIR="."; $env:DEVICE="cuda"; $env:PORT="7861"; .venv\Scripts\python space\app.py
cloudflared tunnel --url http://localhost:7861     # rồi chạy trang demo với --model-url https://<địa chỉ in ra>
```

Prototype hỗ trợ ảnh một tế bào và ảnh nhiều tế bào; mỗi tế bào trả nhãn, xác suất bất thường, độ tin cậy, cảnh báo khi kích thước nằm ngoài phạm vi lúc huấn luyện, và heatmap Integrated Gradients. Độ tin cậy được đo trên C-NMC và quá tự tin trên bệnh nhân mới (xem `docs/DEMO_CONFIDENCE_HEATMAP.md`). Dự án phục vụ nghiên cứu hỗ trợ sàng lọc, không dùng để chẩn đoán.

## Giới hạn còn lại

Detection đạt gần mức đủ nhãn với 20 ảnh và lịch train dài. Classification còn phụ thuộc kích thước tế bào và giảm mạnh trên bệnh nhân mới; chuyển sang nguồn khác cần 20–50 ảnh có nhãn của nguồn đó. Chưa có dữ liệu smear có nhãn bệnh cho từng tế bào nên chưa đo được toàn bộ chuỗi detection + classification. Báo cáo kỹ thuật nằm trong `report/`. Thí nghiệm tiếp theo cần ghi rõ khi sử dụng lại tập test đã xem.

## Nguồn phương pháp

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [Prototypical Networks](https://arxiv.org/abs/1703.05175)
- [DE-ViT](https://github.com/mlzxy/devit)

Trích dẫn và ghi chú license dữ liệu nằm trong [dataset catalog](docs/DATASET_CATALOG.json). Mỗi nguồn dữ liệu, mã upstream và pretrained model có điều kiện sử dụng riêng.
