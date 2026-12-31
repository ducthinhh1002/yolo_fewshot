"""English versions of the report figures, drawn from the published JSON results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report/figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11})
load = lambda name: json.loads((ROOT / 'output/reports' / name).read_text(encoding='utf-8'))

# Figure: preprocessing on AML + label-budget curve
local = load('local_crosssource.json')
records = local['records']


def mean(split, variant, arm, method):
    values = [r['macro_f1'] for r in records if (r['split'], r['variant'], r['arm'], r['method']) == (split, variant, arm, method)]
    return 100 * np.mean(values)


bars = [('Raw image', mean('aml', 'natural', 'raw', 'head_only')),
        ('Whole-image\nmask', mean('aml', 'whole_reinhard', 'reinhard_aug', 'head_only')),
        ('Cell isolated', mean('aml', 'segmented', 'raw', 'head_only')),
        ('Isolated +\nReinhard', mean('aml', 'segmented_reinhard', 'reinhard_aug', 'head_only')),
        ('Isolated, size\nremoved', mean('aml', 'segmented_reinhard_crop', 'reinhard_aug_crop', 'head_only')),
        ('Cell size\nonly', 100 * local['size_only_baseline']['aml']['macro_f1'])]
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
drawn = left.bar([b[0] for b in bars], [b[1] for b in bars], color=['#4477aa'] * 5 + ['#999999'])
left.bar_label(drawn, fmt='%.1f')
left.set(title='AML: linear head by preprocessing vs. size-only control', ylabel='Macro-F1 (%)', ylim=(0, 100))
curve = [r for r in local['curve']['records'] if r['arm'] == 'reinhard_aug' and r['method'] == 'head_only' and r['variant'] != 'whole_reinhard']
shots = sorted({r['shots_per_class'] for r in curve})
for split, label in [('val', 'C-NMC validation'), ('test', 'C-NMC test'), ('aml', 'AML (cell isolated)')]:
    points = [next(r['macro_f1'] for r in curve if r['split'] == split and r['shots_per_class'] == k) for k in shots]
    right.errorbar(shots, [100*p['mean'] for p in points], yerr=[100*p['sd'] for p in points], marker='o', capsize=3, label=label)
right.set(title='Labelled cells needed (300 support trials)', xlabel='Labelled cells per class', ylabel='Macro-F1 (%)',
          xscale='log', ylim=(0, 100))
right.set_xticks(shots, shots)
right.minorticks_off()
right.legend()
fig.tight_layout()
fig.savefig(OUT / 'crosssource_en.png', dpi=170)

# Figure: protocol v1.1
v11 = load('v11.json')
keys = ['size only', 'previous_lora (week 1, no TTA)', 'previous_lora + D8 TTA', 'cv_lora_ensemble + D8 TTA',
        'multi-layer D8 SVM', 'v1.1 ensemble, selected threshold (primary)']
labels = ['Size\nonly', 'LoRA\n(v1.0)', '+ rotation\nTTA', '5-fold LoRA\n+ TTA', 'Multi-layer\nSVM', 'v1.1\n(locked)']
fig, axes = plt.subplots(1, 3, figsize=(17, 4.9))
for axis, name, title in zip(axes, ['cnmc_prelim', 'aml'], ['C-NMC preliminary test (new patients)', 'AML, cell isolated (seen before)']):
    values = [100 * v11['final']['results'][name]['results'][k]['macro_f1'] for k in keys]
    drawn = axis.bar(labels, values, color=['#999999'] + ['#4477aa'] * 4 + ['#228833'])
    axis.bar_label(drawn, fmt='%.1f', fontsize=9)
    axis.set(title=title, ylabel='Macro-F1 (%)', ylim=(0, 100))
    axis.tick_params(axis='x', labelsize=9)
axis = axes[2]
adaptation = v11['adaptation']['records']
for method, label in [('target-only logistic regression', 'Target-only logistic regression'), ('source + target, L2-SP', 'Source + target (L2-SP)'),
                      ('target-only prototype', 'Target-only prototype'), ('source ensemble + threshold from target support', 'Source model + target threshold')]:
    points = [r for r in adaptation if r['method'] == method]
    axis.errorbar([r['shots_per_class'] for r in points], [100*r['macro_f1']['mean'] for r in points],
                  yerr=[100*r['macro_f1']['sd'] for r in points], marker='o', capsize=3, label=label)
axis.axhline(100 * adaptation[0]['macro_f1']['mean'], color='gray', linestyle='--', label='No AML labels')
axis.set(title='AML: adding a few labelled AML cells', xlabel='Labelled AML cells per class', ylabel='Macro-F1 (%)', xscale='log', ylim=(0, 100))
axis.set_xticks([1, 5, 10, 20, 50], [1, 5, 10, 20, 50])
axis.minorticks_off()
axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / 'v11_en.png', dpi=170)

# Detection error examples: the subplot titles are English; drop the Vietnamese suptitle.
image = Image.open(ROOT / 'output/figures/detection23_errors.png')
image.crop((0, int(.075 * image.height), image.width, image.height)).save(OUT / 'detection_errors_en.png')

# Heatmaps: relabel panels in English.
heat = Image.open(ROOT / 'output/figures/demo_heatmaps.png')
fig, axis = plt.subplots(figsize=(12, 3.4))
axis.imshow(heat.crop((0, int(.09 * heat.height), heat.width, heat.height)))
axis.axis('off')
for x, text in zip([.125, .375, .625, .875], ['C-NMC cell, normal', 'C-NMC cell, ALL', 'BCCD smear crop', 'AML cell']):
    axis.text(x, 1.02, text, transform=axis.transAxes, ha='center', fontsize=12)
fig.tight_layout()
fig.savefig(OUT / 'heatmaps_en.png', dpi=170)
print('figures written to', OUT)
