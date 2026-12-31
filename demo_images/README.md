# Ảnh để thử demo

Mở trang demo, chọn đúng chế độ, rồi kéo thả ảnh vào ô "Drop an image here" và bấm **Analyse**.

- `1_single_cell/`: chọn chế độ **Single cell**.
- `2_blood_smear/`: chọn chế độ **Blood smear**.
- `3_should_be_rejected/`: ảnh cố ý sai (chọn **Single cell**), demo phải báo lỗi chứ không trả kết quả.

Ảnh được bốc ngẫu nhiên, không lấy từ tập train và không lựa theo kết quả. Phần trăm là xác suất bất thường; từ 50% trở lên thì demo kết luận "Abnormal".

## Tế bào đơn

Model đúng 8/8 ảnh bất thường và 3/13 ảnh bình thường. Nó hay gọi nhầm tế bào bình thường thành bất thường, đúng như hạn chế nêu trong báo cáo. Đây chỉ là ảnh minh hoạ, không phải số đo độ chính xác.

| Ảnh | Nhãn thật | Demo trả về (LoRA) | |
|---|---|---|---|
| `leukemia_set_ALL_1.png` | Bất thường | Bất thường 92% | ✓ |
| `leukemia_set_ALL_2.png` | Bất thường | Bất thường 90% | ✓ |
| `leukemia_set_ALL_3.png` | Bất thường | Bất thường 74% | ✓ |
| `leukemia_set_normal_1.png` | Bình thường | Bất thường 80% | ✗ |
| `leukemia_set_normal_2.png` | Bình thường | Bình thường 3% | ✓ |
| `leukemia_set_normal_3.png` | Bình thường | Bất thường 64% | ✗ |
| `leukemia_set_normal_4.png` | Bình thường | Bất thường 92% | ✗ |
| `leukemia_set_normal_5.png` | Bình thường | Bình thường 3% | ✓ |
| `leukemia_set_normal_6.png` | Bình thường | Bất thường 63% | ✗ |
| `leukemia_set_normal_7.png` | Bình thường | Bất thường 70% | ✗ |
| `leukemia_set_normal_8.png` | Bình thường | Bình thường 46% | ✓ |
| `new_patient_ALL_1.png` | Bất thường | Bất thường 88% | ✓ |
| `new_patient_ALL_2.png` | Bất thường | Bất thường 76% | ✓ |
| `new_patient_normal_1.png` | Bình thường | Bất thường 80% | ✗ |
| `new_patient_normal_2.png` | Bình thường | Bất thường 70% | ✗ |
| `other_lab_lymphocyte_1.jpg` | Bình thường | Bất thường 90% | ✗ |
| `other_lab_lymphocyte_2.jpg` | Bình thường | Bất thường 65% | ✗ |
| `other_lab_lymphocyte_3.jpg` | Bình thường | Bất thường 75% | ✗ |
| `other_lab_myeloblast_1.jpg` | Bất thường | Bất thường 91% | ✓ |
| `other_lab_myeloblast_2.jpg` | Bất thường | Bất thường 90% | ✓ |
| `other_lab_myeloblast_3.jpg` | Bất thường | Bất thường 91% | ✓ |
| `other_type_basophil.jpg` | (không có trong lúc train) | Bình thường 35% | – |
| `other_type_eosinophil.jpg` | (không có trong lúc train) | Bất thường 55% | – |
| `other_type_monocyte.jpg` | (không có trong lúc train) | Bất thường 87% | – |
| `other_type_neutrophil.jpg` | (không có trong lúc train) | Bất thường 85% | – |

`leukemia_set_*`: C-NMC test. `new_patient_*`: bệnh nhân chưa từng dùng khi phát triển. `other_lab_*`: phòng xét nghiệm khác. `other_type_*`: loại bạch cầu model chưa học, chỉ để xem nó phản ứng ra sao.

## Ảnh phết máu

Dấu ✓ là YOLO tìm đúng số bạch cầu. Các ảnh này không có nhãn bệnh, nên phần bình thường/bất thường không kiểm chứng được.

| Ảnh | Số bạch cầu thật | Demo trả về (LoRA) | |
|---|---|---|---|
| `smear_one_white_cell_1.jpg` | 1 bạch cầu | Bất thường 67% | ✓ |
| `smear_one_white_cell_2.jpg` | 1 bạch cầu | Bất thường 82% | ✓ |
| `smear_one_white_cell_3.jpg` | 1 bạch cầu | Bất thường 80% | ✓ |
| `smear_red_cells_only.jpg` | 0 bạch cầu | Không tìm thấy bạch cầu | ✓ |
| `smear_several_white_cells_1.jpg` | 2 bạch cầu | Bất thường 60%, Bất thường 79% | ✓ |
| `smear_several_white_cells_2.jpg` | 2 bạch cầu | Bình thường 18%, Bình thường 6% | ✓ |

## Ảnh phải bị từ chối

| Ảnh | Mong đợi | Demo trả về (LoRA) | |
|---|---|---|---|
| `blank_white.png` | Báo lỗi | Báo lỗi | ✓ |
| `grey_noise.png` | Báo lỗi | Báo lỗi | ✓ |
| `not_an_image.jpg` | Báo lỗi | Báo lỗi | ✓ |

## Nguồn ảnh

- C-NMC 2019: A. Gupta, R. Gupta, The Cancer Imaging Archive, CC BY 3.0. Đổi từ BMP sang PNG.
- AML-Cytomorphology: C. Matek và cộng sự, The Cancer Imaging Archive, CC BY 3.0.
- BCCD: Shenggan, GitHub, MIT. `smear_red_cells_only.jpg` là một phần cắt ra từ `smear_one_white_cell_2.jpg`.
