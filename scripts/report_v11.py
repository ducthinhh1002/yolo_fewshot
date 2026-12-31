"""Publish protocol v1.1 results from runs/v11."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/v11'
SETS = {'cnmc_prelim': 'C-NMC preliminary test (mới, chưa dùng)', 'cnmc_test': 'C-NMC test cũ (đã xem trước)',
        'aml': 'AML đã tách tế bào (đã xem trước)'}


def load(name):
    return json.loads((RUN / name).read_text(encoding='utf-8'))


def pct(x):
    return f'{100*x:.2f}%'


def row(name, r):
    ci = r.get('patient_ci95')
    ci = f'{100*ci["low95"]:.1f}–{100*ci["high95"]:.1f}' if ci else '–'
    return f'| {name} | {pct(r["macro_f1"])} | {ci} | {pct(r["sensitivity"])} | {pct(r["specificity"])} | {pct(r["auroc"])} |'


def cell_area_by_label(integrity):
    """Median foreground share per class; preliminary labels are read only after the lock."""
    import csv
    import numpy as np
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    sets = {}
    for split in ['train', 'val', 'test']:
        with (ROOT / f'data/splits/cnmc_{split}.csv').open(encoding='utf-8') as stream:
            sets[f'C-NMC {split}'] = [(r['path'], int(r['label'])) for r in csv.DictReader(stream)]
    if (RUN / 'final.lock.json').exists():
        prelim = json.loads((RUN / 'prelim_manifest.json').read_text(encoding='utf-8'))
        with (ROOT / 'data/raw/cnmc/C-NMC_Leukemia/validation_data/C-NMC_test_prelim_phase_data_labels.csv').open(encoding='utf-8') as stream:
            truth = {r['new_names']: int(r['labels']) for r in csv.DictReader(stream)}
        sets['Preliminary test'] = [(r['path'], truth[Path(r['path']).name]) for r in prelim]

    def area(path):
        with Image.open(ROOT / path) as image:
            return float((np.asarray(image.convert('RGB')).max(-1) > 15).mean())

    result = {}
    with ThreadPoolExecutor(8) as pool:
        for name, items in sets.items():
            values = np.array(list(pool.map(area, [p for p, _ in items])))
            labels = np.array([l for _, l in items])
            result[name] = [float(np.median(values[labels == c])) for c in [0, 1]]
    return result


def main():
    integrity, selection, final = load('prelim_integrity.json'), load('selection.json'), load('final.json')
    adaptation = load('adaptation.json') if (RUN / 'adaptation.json').exists() else None
    header = ['| Cấu hình | Macro-F1 | CI95 bệnh nhân | Sensitivity | Specificity | AUROC |', '|---|---:|---:|---:|---:|---:|']
    prelim = final['results']['cnmc_prelim']['results']
    primary = prelim['v1.1 ensemble, selected threshold (primary)']
    old = prelim['previous_lora (week 1, no TTA)']
    lines = [
        '# Giao thức v1.1: LoRA có xoay/lật, ensemble theo CV bệnh nhân, test mới', '',
        'Chạy trên RTX 4060 Laptop. Mọi lựa chọn (epoch, hiệu chuẩn, ngưỡng) dùng điểm out-of-fold của 5 fold theo bệnh nhân trên C-NMC train+val. '
        'Trọng số, hiệu chuẩn và ngưỡng được khóa hash trước khi đọc nhãn preliminary test lần đầu tiên và duy nhất.', '',
        '## Kết quả chính: C-NMC preliminary test', '',
        f'{integrity["images_kept"]} ảnh, {integrity["subjects_kept"]} bệnh nhân không có trong train/val/test. '
        f'Bệnh nhân {", ".join(s.split(":")[1] for s in integrity["excluded_subjects"])} bị loại trước khi đọc nhãn '
        f'vì có {len(integrity["exact_copies_of_development_images"])} ảnh trùng pixel với ảnh validation.', '',
        f'Cấu hình chính v1.1 đạt **{pct(primary["macro_f1"])}** macro-F1, so với {pct(old["macro_f1"])} của LoRA tuần trước '
        f'trên cùng ảnh ({100*(primary["macro_f1"]-old["macro_f1"]):+.2f} điểm).', '', *header]
    lines += [row(k, v) for k, v in prelim.items()]
    sizes = cell_area_by_label(integrity)
    lines += ['', '### Vì sao kết quả trên bệnh nhân mới giảm', '',
              'Diện tích tế bào (trung vị % ảnh, mask nền đen). Ở bệnh nhân mới, tế bào bình thường to gần bằng tế bào ALL, '
              'nên mô hình dựa vào kích thước gọi phần lớn tế bào bình thường là bất thường (specificity sụp).', '',
              '| Tập | Bình thường (hem) | ALL |', '|---|---:|---:|']
    lines += [f'| {name} | {100*v[0]:.1f}% | {100*v[1]:.1f}% |' for name, v in sizes.items()]
    lines += ['', 'Các cải tiến v1.1 (xoay/lật, ensemble, SVM nhiều lớp) tăng điểm trên các bệnh nhân giống tập phát triển '
              'nhưng không khắc phục shortcut kích thước, nên không tổng quát hóa sang bệnh nhân mới.']
    for name in ['cnmc_test', 'aml']:
        lines += ['', f'## {SETS[name]}', '', *header]
        lines += [row(k, v) for k, v in final['results'][name]['results'].items()]
    oof = selection['out_of_fold']
    lines += ['', '## Out-of-fold trên C-NMC train+val (cơ sở chọn cấu hình)', '', *header]
    lines += [row(k, v) for k, v in oof.items()]
    lines += ['', f'Ngưỡng chọn trên out-of-fold: {selection["threshold"]}. Epoch tốt nhất mỗi fold: {selection["epochs"]} '
              '(LoRA không xoay trước đây dừng ở epoch 3).']
    if adaptation:
        lines += ['', '## AML: thích nghi bằng vài ảnh AML có nhãn', '',
                  f'Query cố định {adaptation["query_images"]} ảnh AML, 300 lần lấy support từ phần còn lại. '
                  'Siêu tham số khóa trước khi chạy. AML không có mã bệnh nhân nên support và query có thể cùng bệnh nhân, số liệu có thể lạc quan.', '',
                  '| Ảnh AML có nhãn mỗi lớp | Phương pháp | Macro-F1 | Sensitivity | Specificity |', '|---:|---|---:|---:|---:|']
        for r in adaptation['records']:
            lines.append(f'| {r["shots_per_class"]} | {r["method"]} | {pct(r["macro_f1"]["mean"])} ± {100*r["macro_f1"]["sd"]:.2f} | '
                         f'{pct(r["sensitivity"]["mean"])} | {pct(r["specificity"]["mean"])} |')
    lines += ['', '## Giới hạn', '',
              '- Preliminary test cùng nguồn C-NMC với train, nên đo tổng quát hóa sang bệnh nhân mới, không phải sang phòng xét nghiệm mới.',
              '- C-NMC test cũ và AML đã được xem ở các lượt trước nên chỉ là đánh giá bổ sung.',
              '- Ngưỡng và hiệu chuẩn chọn trên C-NMC. Trên AML, điểm vẫn chưa hiệu chuẩn.',
              '- Mỗi fold một seed. Đường cong và SD thể hiện dao động theo support, không phải CI bệnh nhân.', '',
              '## Chạy lại', '', '```powershell', '.venv\\Scripts\\python scripts\\run_v11.py --stage all',
              '.venv\\Scripts\\python scripts\\report_v11.py', '```', '']
    (ROOT / 'docs/V11_STATUS.md').write_text('\n'.join(lines), encoding='utf-8')
    (ROOT / 'output/reports/v11.json').write_text(json.dumps(
        {'integrity': integrity, 'selection': selection, 'final': final, 'adaptation': adaptation,
         'lock': load('final.lock.json')}, indent=2, ensure_ascii=False), encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = ['size only', 'previous_lora (week 1, no TTA)', 'previous_lora + D8 TTA', 'cv_lora_ensemble + D8 TTA',
            'multi-layer D8 SVM', 'v1.1 ensemble, selected threshold (primary)']
    labels = ['Chỉ kích\nthước', 'LoRA\ntuần trước', '+ TTA\nxoay/lật', 'LoRA 5 fold\n+ TTA', 'SVM nhiều\nlớp', 'v1.1\n(chính)']
    fig, axes = plt.subplots(1, 3 if adaptation else 2, figsize=(17 if adaptation else 12, 4.8))
    for axis, name in zip(axes, ['cnmc_prelim', 'aml']):
        values = [100*final['results'][name]['results'][k]['macro_f1'] for k in keys]
        bars = axis.bar(labels, values, color=['#999999'] + ['#4477aa']*4 + ['#228833'])
        axis.bar_label(bars, fmt='%.1f', fontsize=8)
        axis.set(title=SETS[name], ylabel='Macro-F1 (%)', ylim=(0, 100))
        axis.tick_params(axis='x', labelsize=8)
    if adaptation:
        axis = axes[2]
        for method in dict.fromkeys(r['method'] for r in adaptation['records'] if r['shots_per_class'] > 0):
            points = [r for r in adaptation['records'] if r['method'] == method]
            axis.errorbar([r['shots_per_class'] for r in points], [100*r['macro_f1']['mean'] for r in points],
                          yerr=[100*r['macro_f1']['sd'] for r in points], marker='o', capsize=3, label=method)
        source = next(r for r in adaptation['records'] if r['shots_per_class'] == 0)
        axis.axhline(100*source['macro_f1']['mean'], color='gray', linestyle='--', label='không dùng nhãn AML')
        axis.set(title='AML: thêm vài ảnh có nhãn', xlabel='Ảnh AML mỗi lớp', ylabel='Macro-F1 (%)', xscale='log', ylim=(0, 100))
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / 'output/figures/v11.png', dpi=140)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
