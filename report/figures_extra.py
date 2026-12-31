"""Additional English report figures, all drawn from saved results and the local images."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from bloodcells.data import read_manifest
from bloodcells.segment import isolate_cell, cell_mask
from bloodcells.stain import normalize_reinhard, color_views

OUT = ROOT / 'report/figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11})
report = lambda name: json.loads((ROOT / 'output/reports' / name).read_text(encoding='utf-8'))
image = lambda row: Image.open(ROOT / row['path']).convert('RGB')
reference = json.loads((ROOT / 'runs/local_crosssource/reference.json').read_text(encoding='utf-8'))
SHOTS = [1, 5, 10, 20]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)
    print('wrote', name)


# 1. Dataset examples
cnmc, aml = read_manifest('data/splits/cnmc_train.csv'), read_manifest('data/splits/aml_external_test.csv')
bccd = read_manifest('data/splits/bccd_train.csv')[0]
with (ROOT / 'data/manifests/bccd_boxes.csv').open(encoding='utf-8') as stream:
    boxes = [r for r in csv.DictReader(stream) if r['sample_id'] == bccd['sample_id']]
picks = [(next(r for r in cnmc if r['label'] == '0'), 'C-NMC: normal precursor (hem)'),
         (next(r for r in cnmc if r['label'] == '1'), 'C-NMC: B-ALL blast'),
         (next(r for r in aml if r['label'] == '0'), 'AML: typical lymphocyte (LYT)'),
         (next(r for r in aml if r['label'] == '1'), 'AML: myeloblast (MYO)')]
fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), gridspec_kw={'width_ratios': [1, 1, 1, 1, 1.4]})
for axis, (row, title) in zip(axes, picks):
    axis.imshow(image(row)); axis.set_title(title, fontsize=11); axis.axis('off')
axes[4].imshow(image(bccd)); axes[4].set_title('BCCD smear with WBC box', fontsize=11); axes[4].axis('off')
for b in boxes:
    x1, y1, x2, y2 = [float(b[k]) for k in ['xmin', 'ymin', 'xmax', 'ymax']]
    axes[4].add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor='#00d084', linewidth=2.5))
save(fig, 'datasets_en.png')

# 2. Preprocessing: C-NMC colour steps and the AML mask bug and fix
val = read_manifest('data/splits/cnmc_val.csv')
c_row, a_rows = val[0], [aml[5], aml[4200]]
fig, axes = plt.subplots(3, 4, figsize=(13, 10))
c = image(c_row)
row0 = [(c, 'C-NMC original'), (normalize_reinhard(c, reference), 'Reinhard'),
        (color_views(normalize_reinhard(c, reference), c_row['sample_id'], 20261115, 4)[1], 'Reinhard + colour view'),
        (color_views(normalize_reinhard(c, reference), c_row['sample_id'], 20261115, 4)[2], 'another colour view')]
for axis, (im, title) in zip(axes[0], row0):
    axis.imshow(im); axis.set_title(title); axis.axis('off')
for r, row in enumerate(a_rows, start=1):
    a = image(row)
    mask = np.asarray(a).max(-1) > 15
    isolated, _ = isolate_cell(a)
    panels = [(a, f'AML {row["source_label"]} original'), (normalize_reinhard(a, reference), f'whole-image mask covers {100*mask.mean():.0f}%'),
              (isolated, 'cell isolated'), (normalize_reinhard(isolated, reference), 'isolated + Reinhard')]
    for axis, (im, title) in zip(axes[r], panels):
        axis.imshow(im); axis.set_title(title); axis.axis('off')
save(fig, 'preprocessing_en.png')

# 3. Cell isolation on BCCD validation crops
with (ROOT / 'data/manifests/bccd_boxes.csv').open(encoding='utf-8') as stream:
    allboxes = {}
    for r in csv.DictReader(stream):
        allboxes.setdefault(r['sample_id'], []).append([int(float(r[k])) for k in ['xmin', 'ymin', 'xmax', 'ymax']])
crops = []
for row in read_manifest('data/splits/bccd_val.csv'):
    if len(allboxes.get(row['sample_id'], [])) != 1:
        continue
    x1, y1, x2, y2 = allboxes[row['sample_id']][0]
    side = int(1.9*max(x2-x1, y2-y1)); left, top = max(0, (x1+x2-side)//2), max(0, (y1+y2-side)//2)
    crops.append(np.asarray(image(row))[top:top+side, left:left+side])
fig, axes = plt.subplots(2, 6, figsize=(15, 5.4))
for i, crop in enumerate(crops[::max(1, len(crops)//6)][:6]):
    axes[0, i].imshow(crop); axes[0, i].axis('off')
    mask = cell_mask(Image.fromarray(crop))
    shown = crop.copy(); shown[~mask] = (shown[~mask] * .2).astype('uint8')
    axes[1, i].imshow(shown); axes[1, i].axis('off')
axes[0, 0].set_title('BCCD validation crops', loc='left'); axes[1, 0].set_title('isolated cell (background dimmed)', loc='left')
save(fig, 'segmentation_en.png')

# 4. Few-shot curves (C-NMC test, protocol v1.0) and validation development curves
final23 = report('final23_server.json')['summary']
week21 = report('week21_server.json')['classification']['summary']
names = {'baseline': 'Cosine prototype', 'head_only': 'Linear head', 'protonet': 'ProtoNet projection', 'lora': 'LoRA + head'}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for method, label in names.items():
    v = [week21[method][str(k)]['macro_f1'] for k in SHOTS]
    axes[0].errorbar(SHOTS, [100*x['mean'] for x in v], yerr=[100*x['sd'] for x in v], marker='o', capsize=3, label=label)
    t = [next(r for r in final23 if r['dataset'] == 'cnmc' and r['method'] == method and r['shots_per_class'] == k)['macro_f1'] for k in SHOTS]
    axes[1].errorbar(SHOTS, [100*x['mean'] for x in t], yerr=[100*x['sd'] for x in t], marker='o', capsize=3, label=label)
for axis, title in zip(axes, ['C-NMC validation (development)', 'C-NMC test (locked configuration)']):
    axis.set(title=title, xlabel='Labelled cells per class', ylabel='Macro-F1 (%)', xticks=SHOTS, ylim=(20, 80)); axis.grid(alpha=.25); axis.legend(fontsize=9)
save(fig, 'fewshot_en.png')

# 5. Stain ablation
stain = report('stain_ablation.json')['summary']
modes = {'original': 'Original', 'augmentation': '+ colour augmentation', 'reinhard': '+ Reinhard', 'reinhard_augmentation': '+ Reinhard + augmentation'}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for mode, label in modes.items():
    group = [r for r in stain if r['mode'] == mode]
    axes[0].plot(SHOTS, [100*r['macro_f1']['mean'] for r in group], marker='o', label=label)
twenty = [next(r for r in stain if r['mode'] == m and r['shots_per_class'] == 20) for m in modes]
x = np.arange(4)
axes[1].bar(x - .18, [100*r['selection_f1'] for r in twenty], .36, label='Selection patients')
axes[1].bar(x + .18, [100*r['evaluation_f1'] for r in twenty], .36, label='Evaluation patients')
axes[1].set_xticks(x, ['Original', 'Aug.', 'Reinhard', 'Both'])
axes[0].set(title='C-NMC validation, 300 supports, frozen cosine prototype', xlabel='Labelled cells per class', ylabel='Macro-F1 (%)', xticks=SHOTS)
axes[1].set(title='20-shot, patient-disjoint development split', ylabel='Macro-F1 (%)', ylim=(50, 70))
for axis in axes:
    axis.grid(alpha=.25); axis.legend(fontsize=9)
save(fig, 'stain_ablation_en.png')

# 6. Self-supervised learning
ssl = report('ssl23_server.json')
history, summary = ssl['training']['history'], ssl['validation']['summary']
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for key, label in [('dino', 'DINO cross-view'), ('ibot', 'iBOT masked patch'), ('koleo', 'KoLeo')]:
    axes[0].plot([r['epoch'] for r in history], [r[key] for r in history], marker='o', label=label)
for name, label in [('original', 'Original DINOv2'), ('ssl_epoch5', 'SSL epoch 5'), ('ssl_epoch10', 'SSL epoch 10')]:
    group = [r for r in summary if r['checkpoint'] == name]
    axes[1].errorbar(SHOTS, [100*r['macro_f1']['mean'] for r in group], yerr=[100*r['macro_f1']['sd'] for r in group], marker='o', capsize=3, label=label)
axes[0].set(title='Self-supervised objectives (unlabelled C-NMC train)', xlabel='Epoch', ylabel='Loss')
axes[1].set(title='Frozen cosine prototype, C-NMC validation', xlabel='Labelled cells per class', ylabel='Macro-F1 (%)', xticks=SHOTS, ylim=(20, 80))
for axis in axes:
    axis.grid(alpha=.25); axis.legend(fontsize=9)
save(fig, 'ssl_en.png')

# 7. Detection by shot and the training-schedule comparison
detection = report('detection_trials.json')['summary']
improve = report('improve23_server.json')['comparison']['test']
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for method, label in [('yolo_matched', 'YOLO11n, 15 epochs'), ('devit', 'DE-ViT')]:
    group = [r for r in detection if r['method'] == method]
    group = sorted(group, key=lambda r: r['shots_per_class'])
    axes[0].errorbar(SHOTS, [r['ap50_mean'] for r in group], yerr=[r['ap50_sd'] for r in group], marker='o', capsize=3, label=label)
axes[0].set(title='BCCD test, 30 paired support trials', xlabel='Annotated WBC images', ylabel='AP50 (%)', xticks=SHOTS, ylim=(0, 100))
keys = [('few20_epoch15_final', '20 images\n15 epochs, 30 trials'), ('few20_long_best_validation', '20 images\nlong + best-val, 5 trials'), ('full205_long_best_validation', '205 images\nlong + best-val')]
x = np.arange(3)
short = next(r for r in detection if r['method'] == 'yolo_matched' and r['shots_per_class'] == 20)
axes[1].bar(x - .18, [short['ap50_mean']] + [100*improve[k]['ap50']['mean'] for k, _ in keys[1:]], .36, label='AP50')
axes[1].bar(x + .18, [short['ap50_95_mean']] + [100*improve[k]['ap_50_95']['mean'] for k, _ in keys[1:]], .36, label='AP50-95')
axes[1].set_xticks(x, [l for _, l in keys])
axes[1].set(title='YOLO11n: training schedule vs. label budget (test)', ylabel='AP (%)', ylim=(0, 100))
for axis in axes:
    axis.grid(alpha=.25); axis.legend(fontsize=9)
save(fig, 'detection_en.png')

# 8. Full-data learning curves (local run, Reinhard + augmentation, seed 20261115)
fig, axis = plt.subplots(figsize=(8, 4.4))
for method, label in [('head_only', 'Linear head'), ('protonet', 'ProtoNet projection'), ('lora', 'LoRA last 4 blocks')]:
    h = json.loads((ROOT / f'runs/local_crosssource/models/reinhard_aug/20261115/{method}/history.json').read_text(encoding='utf-8'))
    axis.plot([r['epoch'] for r in h], [100*r['macro_f1'] for r in h], label=label)
axis.set(title='Training on all 3,455 C-NMC cells: validation macro-F1 per epoch', xlabel='Epoch', ylabel='Macro-F1 (%)', ylim=(60, 90))
axis.grid(alpha=.25); axis.legend()
save(fig, 'full_training_en.png')

# 9. Cell area by class: training vs. new patients
prelim = json.loads((ROOT / 'runs/v11/prelim_manifest.json').read_text(encoding='utf-8'))
with (ROOT / 'data/raw/cnmc/C-NMC_Leukemia/validation_data/C-NMC_test_prelim_phase_data_labels.csv').open(encoding='utf-8') as stream:
    truth = {r['new_names']: int(r['labels']) for r in csv.DictReader(stream)}
area = lambda path: float((np.asarray(Image.open(ROOT / path).convert('RGB')).max(-1) > 15).mean())
sets = {'C-NMC train': [(r['path'], int(r['label'])) for r in cnmc],
        'C-NMC test': [(r['path'], int(r['label'])) for r in read_manifest('data/splits/cnmc_test.csv')],
        'Preliminary test\n(new patients)': [(r['path'], truth[Path(r['path']).name]) for r in prelim]}
fig, axis = plt.subplots(figsize=(9.5, 4.6))
positions, data, colours = [], [], []
for i, (name, items) in enumerate(sets.items()):
    values = np.array([area(p) for p, _ in items]) * 100
    labels = np.array([l for _, l in items])
    for j, c in enumerate([0, 1]):
        positions.append(3*i + j); data.append(values[labels == c]); colours.append(['#4477aa', '#ee6677'][j])
parts = axis.violinplot(data, positions=positions, showmedians=True)
for body, colour in zip(parts['bodies'], colours):
    body.set_facecolor(colour); body.set_alpha(.6)
axis.set_xticks([.5, 3.5, 6.5], list(sets))
axis.set(ylabel='Cell area (% of the 450 x 450 frame)', title='Cell size by class: blue normal (hem), red B-ALL')
axis.grid(axis='y', alpha=.25)
save(fig, 'cell_area_en.png')

# 10. AML confusion matrices before and after cell isolation (linear head, seed 20261115)
records = report('local_crosssource.json')['records']
pick = lambda variant: next(r for r in records if r['split'] == 'aml' and r['variant'] == variant and r['arm'] == 'reinhard_aug'
                            and r['method'] == 'head_only' and r['seed'] == 20261115)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
for axis, (variant, title) in zip(axes, [('whole_reinhard', 'Whole-image mask'), ('segmented_reinhard', 'Cell isolated')]):
    r = pick(variant)
    matrix = np.array([[r['tn'], r['fp']], [r['fn'], r['tp']]])
    axis.imshow(matrix, cmap='Blues')
    for (i, j), v in np.ndenumerate(matrix):
        axis.text(j, i, f'{v:,}', ha='center', va='center', fontsize=14, color='white' if v > matrix.max()/2 else 'black')
    axis.set_xticks([0, 1], ['predicted LYT', 'predicted MYO']); axis.set_yticks([0, 1], ['true LYT', 'true MYO'])
    axis.set_title(f'{title}\nmacro-F1 {100*r["macro_f1"]:.1f}%')
save(fig, 'aml_confusion_en.png')

# 11. Reliability diagram of the demo LoRA
calibration = json.loads((ROOT / 'runs/local_crosssource/demo_calibration.json').read_text(encoding='utf-8'))['models']['lora']
fig, axis = plt.subplots(figsize=(6.4, 5.2))
axis.plot([.5, 1], [.5, 1], color='gray', linestyle='--', label='perfect calibration')
for key, label in [('cnmc_test_before', 'C-NMC test'), ('cnmc_prelim_before', 'Preliminary test (new patients)')]:
    bins = calibration[key]['reliability']
    axis.plot([b['confidence'] for b in bins], [b['accuracy'] for b in bins], marker='o', label=f'{label}, ECE {100*calibration[key]["ece"]:.1f}%')
axis.set(xlabel='Stated confidence', ylabel='Observed accuracy', title='LoRA confidence vs. accuracy', xlim=(.5, 1), ylim=(.4, 1))
axis.grid(alpha=.25); axis.legend(fontsize=9)
save(fig, 'reliability_en.png')

# 12. DE-ViT on the classification task (full run)
devit = report('devit_classification_full.json')['records']
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
for axis, name, title in zip(axes, ['cnmc_test', 'aml'], ['C-NMC test (500 images)', 'AML, cell isolated (500 images)']):
    for method in ['DE-ViT', 'cosine prototype', 'linear head']:
        shots = sorted({r['shots_per_class'] for r in devit})
        values = [[r['macro_f1'] for r in devit if r['set'] == name and r['method'] == method and r['shots_per_class'] == k] for k in shots]
        axis.errorbar(shots, [100*np.mean(v) for v in values], yerr=[100*np.std(v, ddof=1) for v in values], marker='o', capsize=3, label=method)
    axis.set(title=title, xlabel='Labelled cells per class', ylabel='Macro-F1 (%)', ylim=(20, 90), xticks=shots); axis.grid(alpha=.25); axis.legend(fontsize=9)
save(fig, 'devit_en.png')
