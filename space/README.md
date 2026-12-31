---
title: Few-shot Blood Cell Screening
emoji: 🔬
colorFrom: indigo
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: agpl-3.0
short_description: Normal vs abnormal blood cells, with heatmaps
---

# Few-shot Learning in Blood Cancer Cell Detection: hosted demo

This Space runs the research prototype of the project: it localises white blood cells on a smear image and classifies each cell as normal or abnormal (B-ALL blast against normal B-cell precursor), with a confidence score and an Integrated-Gradients heatmap.

**This is not a diagnostic tool.** It has not been validated clinically. On patients it has never seen, the classifier flags most normal cells as abnormal.

Code, evaluation protocol and technical report: https://github.com/ducthinhh1002/yolo_fewshot

## How to use it

Open the page above, choose **Single cell** or **Blood smear**, pick a classifier, upload an image or click an example, and press **Analyse**. The first request after a pause can take a minute or two while the Space wakes up and loads the models. A cell takes about 2 to 4 seconds on the CPU of this Space.

Images are sent to this Space for analysis and are not stored.

## Calling the model from code

```bash
curl -X POST --data-binary @cell.png \
  "https://peterparrker123-fewshot-blood-cell-screening.hf.space/api/analyze?mode=cell&method=lora"
```

| Parameter | Values |
|---|---|
| `mode` | `cell` (one cell per image) or `smear` (YOLO finds up to ten white blood cells) |
| `method` | `lora` (best), `protonet`, `baseline` (cosine prototype) |
| `lang` | `en` (default) or `vi` for messages |

The answer is JSON. Each entry of `cells` has `label` (0 normal, 1 abnormal), `score_abnormal`, `confidence`, `cell_area_fraction`, `cell_size_in_training_range` and `heatmap` (a PNG data URL). In smear mode each cell also has `box_xyxy` and `wbc_confidence`, and `original` is the image with the boxes drawn. `GET /api/health` reports whether the models are loaded.

## Models

- Backbone: DINOv2 ViT-S/14 (`facebook/dinov2-small`), frozen or adapted with LoRA (rank 8) on the last four blocks.
- Classifiers: LoRA with a linear head, a Prototypical-Network projection, and a cosine prototype, trained on the 3,455 training cells of C-NMC 2019.
- Detector: YOLO11n trained on the 205 training images of BCCD.

**The trained weights are not distributed.** They are loaded by this Space from a private repository; only the service above is public.

## Results

| C-NMC, macro-F1 at threshold 0.5 (3 seeds) | Validation | Test |
|---|---|---|
| Cosine prototype | 78.8% | 64.1% |
| Linear head | 84.0% | 71.1% |
| ProtoNet projection | 83.8% | 71.2% |
| LoRA + head | 85.5% | 75.3% |

Detector: AP50 98.5% on BCCD test. On the untouched C-NMC preliminary test (27 new patients) the LoRA classifier of this demo reaches 59.9% macro-F1.

## Limitations

- **Size shortcut.** Much of the classification performance comes from cell size; with size removed, performance on another source falls to about 50%.
- **New patients.** Normal cells of unseen patients are often as large as blasts, and the classifier calls most of them abnormal.
- **Confidence.** Calibration error is 2.1% on C-NMC test and 10.5% on new patients (stated confidence 78.5%, accuracy 69.6%).
- **Smear mode** only shows the integration of detector and classifier: no public smear has a disease label per cell, so it is not validated.

## Data and licences

The example images are samples of public datasets: C-NMC 2019 and AML-Cytomorphology (The Cancer Imaging Archive, CC BY 3.0) and BCCD (MIT). The detector was trained with Ultralytics YOLO (AGPL-3.0); the backbone is DINOv2 (Apache-2.0).

- A. Gupta and R. Gupta, "ALL Challenge dataset of ISBI 2019 (C-NMC 2019)," The Cancer Imaging Archive, 2019.
- C. Matek, S. Schwarz, C. Marr and K. Spiekermann, "A single-cell morphological dataset of leukocytes from AML patients and non-malignant controls," The Cancer Imaging Archive, 2019.
- Shenggan, "BCCD Dataset," GitHub repository.
