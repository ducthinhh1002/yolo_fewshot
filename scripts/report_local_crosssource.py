"""Publish the local cross-source rerun, including controls.

Default: runs/local_crosssource (1 LoRA model). --full: runs/local_crosssource_full (15 LoRA models).
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FULL = '--full' in sys.argv
NAME = 'local_crosssource_full' if FULL else 'local_crosssource'
OUT = ROOT / 'runs' / NAME
ARMS = {'raw': 'Gốc', 'aug': 'Color aug', 'reinhard': 'Reinhard', 'reinhard_aug': 'Reinhard + aug',
        'reinhard_aug_crop': 'Reinhard + aug, bỏ kích thước'}
VARIANTS = {'natural': 'ảnh nguyên', 'whole_reinhard': 'Reinhard mask lỗi', 'segmented': 'tách tế bào',
            'segmented_reinhard': 'tách + Reinhard', 'segmented_reinhard_crop': 'tách + Reinhard + crop'}
METHODS = {'cosine': 'Cosine', 'head_only': 'Head', 'protonet': 'ProtoNet', 'lora': 'LoRA'}


def load(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def main():
    evaluation, curve, lock = load('evaluation.json'), load('curve.json'), load('protocol.lock.json')
    records = evaluation['records']
    size = evaluation['size_only_baseline']
    groups = defaultdict(list)
    for r in records:
        groups[r['split'], r['variant'], r['arm'], r['method']].append(r)

    def value(key, metric='macro_f1'):
        return 100*np.mean([r[metric] for r in groups[key]])

    def cell(key, metric='macro_f1'):
        return f'{value(key, metric):.2f}%' if groups.get(key) else 'chưa chạy'

    def size_bullet():
        best = max((k for k in groups if k[0] == 'aml'), key=value)
        base = f'- **Đối chứng chỉ dùng kích thước tế bào đạt {100*size["aml"]["macro_f1"]:.2f}% trên AML**'
        crop = (f'Khi crop bỏ kích thước, Head còn {cell(("aml","segmented_reinhard_crop","reinhard_aug_crop","head_only"))}'
                + (f', LoRA còn {cell(("aml","segmented_reinhard_crop","reinhard_aug_crop","lora"))}' if groups.get(("aml","segmented_reinhard_crop","reinhard_aug_crop","lora")) else '') + '.')
        if value(best) <= 100*size['aml']['macro_f1']:
            return base + f', cao hơn trung bình của mọi model sâu đã chạy. {crop} Chưa có bằng chứng model chuyển được đặc trưng hình thái bệnh sang AML.'
        return (base + f'. Chỉ {METHODS[best[3]]} train {ARMS[best[2]]}, AML {VARIANTS[best[1]]}, vượt nó: {cell(best)} '
                f'(+{value(best) - 100*size["aml"]["macro_f1"]:.2f} điểm). {crop} Model vẫn dựa chủ yếu vào kích thước khi sang AML.')

    lines = [
        '# Đánh giá khác nguồn sau khi sửa tiền xử lý', '',
        ('Chạy trên RTX 4060 Laptop 8GB. Head, ProtoNet và LoRA là trung bình 3 seed trên cả 5 cấu hình màu. Cosine là tất định.' if FULL else 'Chạy trên RTX 4060 Laptop 8GB. Head và ProtoNet là trung bình 3 seed. LoRA mới có 1 seed, 1 cấu hình. Cosine là tất định.'), '',
        '## Kết luận', '',
        '- Mask Reinhard cũ (`max RGB > 15`) phủ gần như toàn bộ ảnh AML nền sáng. Bảng trong `FULL_AML_STATUS.md` không dùng để kết luận về domain shift.',
        f'- Với Reinhard + aug, tách tế bào đưa Head trên AML từ {cell(("aml","whole_reinhard","reinhard_aug","head_only"))} lên {cell(("aml","segmented_reinhard","reinhard_aug","head_only"))}, LoRA từ {cell(("aml","whole_reinhard","reinhard_aug","lora"))} lên {cell(("aml","segmented_reinhard","reinhard_aug","lora"))}.',
        f'- Ảnh AML nguyên, không Reinhard, cũng chỉ đạt {cell(("aml","natural","raw","head_only"))} với Head. Phần cải thiện đến từ tách nền. Reinhard không cho thêm lợi ích rõ: chỉ tách nền đạt {cell(("aml","segmented","raw","head_only"))}.',
        size_bullet(), '',
        '## AML, 7.205 ảnh, ngưỡng 0,5', '',
        '| Train | AML đầu vào | Phương pháp | Macro-F1 | Sensitivity | Specificity | AUROC |', '|---|---|---|---:|---:|---:|---:|']
    for key in [k for k in groups if k[0] == 'aml']:
        numbers = ' | '.join(cell(key, m) for m in ['macro_f1', 'sensitivity', 'specificity', 'auroc'])
        lines.append(f'| {ARMS[key[2]]} | {VARIANTS[key[1]]} | {METHODS[key[3]]} | {numbers} |')
    lines.append('| Chỉ kích thước | tách tế bào | Logistic regression | ' + ' | '.join(
        f'{100*size["aml"][m]:.2f}%' for m in ['macro_f1', 'sensitivity', 'specificity', 'auroc']) + ' |')
    for split, title in [('val', 'C-NMC validation, dùng chọn checkpoint'), ('test', 'C-NMC test, đã xem ở các lượt trước')]:
        lines += ['', f'## {title}', '', '| Train | Cosine | Head | ProtoNet | LoRA |', '|---|---:|---:|---:|---:|']
        for arm, label in ARMS.items():
            family = {'raw': 'raw', 'aug': 'raw', 'reinhard_aug_crop': 'crop'}.get(arm, 'reinhard')
            lines.append(f'| {label} | ' + ' | '.join(cell((split, family, arm, m)) for m in METHODS) + ' |')
        ci = size[split]['patient_ci95']
        lines += ['', f'Chỉ kích thước: {100*size[split]["macro_f1"]:.2f}% (CI95 theo bệnh nhân {100*ci["low95"]:.1f}–{100*ci["high95"]:.1f}%).']

    chosen = [r for r in curve['records'] if r['arm'] == 'reinhard_aug' and r['method'] == 'head_only'
              and r['variant'] != 'whole_reinhard']
    shots = sorted({r['shots_per_class'] for r in chosen})
    lines += ['', '## Cần bao nhiêu ảnh mỗi lớp', '',
              'Head trên DINOv2 đóng băng, Reinhard + aug, 300 bộ support lồng nhau. K ≤ 20 trùng episode chuẩn của repo.', '',
              '| Ảnh mỗi lớp | C-NMC val | C-NMC test | AML đã tách |', '|---:|---:|---:|---:|']
    for k in shots:
        found = {r['split']: r['macro_f1'] for r in chosen if r['shots_per_class'] == k}
        lines.append(f'| {k} | ' + ' | '.join(f'{100*found[s]["mean"]:.2f} ± {100*found[s]["sd"]:.2f}%' for s in ['val', 'test', 'aml']) + ' |')
    lines += ['', '## Giao thức và giới hạn', '',
              '- Tách tế bào chọn trên BCCD train và kiểm tra trên BCCD val (IoU khung trung bình 0,792). Bốn ảnh AML đã được xem khi chẩn đoán lỗi. Nhãn và điểm AML không dùng để chọn tham số.',
              '- Checkpoint chọn bằng C-NMC val và khóa hash trước khi inference test/AML. Test và AML đều đã xem ở lượt trước nên đây là đánh giá bổ sung.',
              ('- Lượt đủ 15 LoRA (`configs/local_crosssource_full.json`). Cùng seed 20261115, Reinhard + aug cho model khác lượt 1 model trước (GPU không tất định): val 85,91% so với 85,30%, AML 63,17% so với 69,57%. Seed nên được hiểu là một lần lấy mẫu, không phải bản sao chính xác.' if FULL else '- Lịch LoRA được giảm còn 1 model trước khi mở test vì lúc đó máy chạy pin. `configs/local_crosssource_full.json` là lượt đủ 15 model.'),
              '- AML khác cả nguồn, dòng bệnh và loại tế bào âm tính, không có mã bệnh nhân. C-NMC val chỉ có 3 bệnh nhân lớp bình thường.',
              '- SD của đường cong là dao động theo support, không phải CI theo bệnh nhân.', '',
              '## Chạy lại', '', '```powershell',
              '.venv\\Scripts\\python scripts\\run_local_crosssource.py' + (' --config configs\\local_crosssource_full.json' if FULL else '') + ' --stage all',
              '.venv\\Scripts\\python scripts\\report_local_crosssource.py' + (' --full' if FULL else ''), '```', '']
    (ROOT / f'docs/{NAME.upper()}_STATUS.md').write_text('\n'.join(lines), encoding='utf-8')
    (ROOT / f'output/reports/{NAME}.json').write_text(
        json.dumps({**evaluation, 'curve': curve, 'protocol': lock}, indent=2), encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2))
    bars = [('Ảnh nguyên', value(('aml', 'natural', 'raw', 'head_only'))),
            ('Mask lỗi', value(('aml', 'whole_reinhard', 'reinhard_aug', 'head_only'))),
            ('Tách tế bào', value(('aml', 'segmented', 'raw', 'head_only'))),
            ('Tách +\nReinhard', value(('aml', 'segmented_reinhard', 'reinhard_aug', 'head_only'))),
            ('Tách, bỏ\nkích thước', value(('aml', 'segmented_reinhard_crop', 'reinhard_aug_crop', 'head_only'))),
            ('Chỉ kích\nthước', 100*size['aml']['macro_f1'])]
    drawn = left.bar([b[0] for b in bars], [b[1] for b in bars], color=['#4477aa']*5 + ['#999999'])
    left.bar_label(drawn, fmt='%.1f')
    left.set(title='AML: Head theo tiền xử lý, so với đối chứng kích thước', ylabel='Macro-F1 (%)', ylim=(0, 100))
    for split, label in [('val', 'C-NMC val'), ('test', 'C-NMC test'), ('aml', 'AML đã tách')]:
        points = [next(r['macro_f1'] for r in chosen if r['split'] == split and r['shots_per_class'] == k) for k in shots]
        right.errorbar(shots, [100*p['mean'] for p in points], yerr=[100*p['sd'] for p in points], marker='o', capsize=3, label=label)
    right.set(title='Số ảnh có nhãn cần thiết (300 bộ support)', xlabel='Ảnh mỗi lớp', ylabel='Macro-F1 (%)', xscale='log', ylim=(0, 100))
    right.set_xticks(shots, shots)
    right.minorticks_off()
    right.legend()
    fig.tight_layout()
    fig.savefig(ROOT / f'output/figures/{NAME}.png', dpi=140)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
