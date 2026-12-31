"""Publish DE-ViT local reproduction and its paired cell-classification comparison.

Default: reduced run in runs/devit_classification. --full: runs/devit_classification_full.
"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FULL = '--full' in sys.argv
NAME = 'devit_classification_full' if FULL else 'devit_classification'
RUN = ROOT / 'runs' / NAME
NAMES = {'cnmc_test': 'C-NMC test', 'aml': 'AML đã tách tế bào'}


def main():
    reproduction = json.loads((ROOT / 'runs/devit_classification/bccd_reproduction.json').read_text(encoding='utf-8'))
    data = json.loads((RUN / 'classification.json').read_text(encoding='utf-8'))
    records = data['records']
    groups = {}
    for r in records:
        groups.setdefault((r['set'], r['method'], r['shots_per_class']), []).append(r)
    trials = sorted({r['trial'] for r in records})
    shots = sorted({r['shots_per_class'] for r in records})
    lines = ['# DE-ViT trên máy local và trong bài phân loại tế bào', '',
             '## Chạy được trên Windows, tái lập kết quả server', '',
             'Mã tác giả ở commit đã pin, checkpoint chính thức (SHA-256 khớp bản ghi trên server). Không build extension C++: '
             'phần đó chỉ phục vụ box xoay và deformable conv, DE-ViT không gọi tới. Script thay bằng stub, nếu bị gọi sẽ báo lỗi.', '',
             '| Shot | AP50 BCCD val trên máy local | AP50 server (tuần 21) | Giây/ảnh |', '|---:|---:|---:|---:|']
    for k, value in reproduction['local'].items():
        lines.append(f'| {k} | {100*value["ap50"]:.2f}% | {100*reproduction["server_week21_ap50"][k]:.2f}% | {value["seconds_per_image"]:.2f} |')
    lines += ['', '## Cùng bài phân loại hem/ALL với các phương pháp khác', '',
              f'Prototype hem và ALL lấy từ K tế bào support của trial {trials[0]}–{trials[-1]} (episode chuẩn), trung bình đặc trưng patch của DE-ViT trong mask tế bào. '
              'Checkpoint không fine-tune. Mỗi ảnh: p(ALL) = điểm detection cao nhất của ALL / (tổng điểm cao nhất của ALL và hem), ngưỡng 0,5. '
              'Cosine prototype và linear head dùng DINOv2 đóng băng trên **đúng cùng support và cùng ảnh query**, cùng tiền xử lý Reinhard (AML tách tế bào trước).', '',
              f'Query: {data["query_per_set"]} ảnh mỗi tập, cân bằng hai lớp, chọn ngẫu nhiên cố định. ' + (f'Lượt đầy đủ: {len(trials)} trial, {", ".join(map(str, shots))} shot.' if FULL else f'Vì DE-ViT chạy khoảng 0,5 giây/ảnh, lượt này giới hạn ở {len(trials)} trial và {", ".join(map(str, shots))} shot.'), '',
              '| Tập | Shot | Phương pháp | Macro-F1 (TB ± SD) | Sensitivity | Specificity | AUROC |', '|---|---:|---|---:|---:|---:|---:|']
    for name in NAMES:
        for k in shots:
            for method in ['DE-ViT', 'cosine prototype', 'linear head']:
                g = groups.get((name, method, k), [])
                if not g:
                    continue
                f1 = [x['macro_f1'] for x in g]
                lines.append(f'| {NAMES[name]} | {k} | {method} | {100*np.mean(f1):.2f} ± {100*np.std(f1, ddof=1):.2f}% | '
                             f'{100*np.mean([x["sensitivity"] for x in g]):.1f}% | {100*np.mean([x["specificity"] for x in g]):.1f}% | '
                             f'{100*np.mean([x["auroc"] for x in g]):.1f}% |')
    empty = sum(r['images_without_detection'] for r in records if r['method'] == 'DE-ViT')
    lines += ['', f'Số lượt ảnh DE-ViT không trả về detection nào cho hem/ALL: {empty}.', '',
              '## Giới hạn', '',
              '- DE-ViT được thiết kế để phát hiện vật thể. Dùng nó phân loại ảnh một tế bào là cách áp dụng của nhóm, không phải benchmark gốc của tác giả.',
              f'- {len(trials)} trial và {data["query_per_set"]} ảnh mỗi tập nên sai số lớn hơn bảng 300 trial; SD phản ánh dao động theo support.',
              '- Các phép so khác (LoRA, ProtoNet few-shot) không có trên đúng tập query rút gọn này nên không đưa vào bảng.', '',
              '## Chạy lại', '', '```powershell',
              '$env:PYTHONUTF8 = "1"',
              '.venv-devit\\Scripts\\python scripts\\run_devit_classification.py --bccd',
              '.venv-devit\\Scripts\\python scripts\\run_devit_classification.py' + (' --full' if FULL else ''),
              '.venv-devit\\Scripts\\python scripts\\report_devit_classification.py' + (' --full' if FULL else ''), '```', '',
              'Cài đặt: clone DE-ViT vào `vendor/devit` ở commit `9cab390`, chạy `scripts/patch_devit_compat.py`, cài `requirements-devit.txt` vào `.venv-devit`, '
              'tải weight bằng `scripts/download_devit_weights.py`.', '']
    (ROOT / f'docs/{NAME.upper()}_STATUS.md').write_text('\n'.join(lines), encoding='utf-8')
    (ROOT / f'output/reports/{NAME}.json').write_text(
        json.dumps({'bccd_reproduction': reproduction, **data}, indent=2), encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for axis, name in zip(axes, NAMES):
        for method in ['DE-ViT', 'cosine prototype', 'linear head']:
            means = [100*np.mean([x['macro_f1'] for x in groups[(name, method, k)]]) for k in shots]
            sds = [100*np.std([x['macro_f1'] for x in groups[(name, method, k)]], ddof=1) for k in shots]
            axis.errorbar(shots, means, yerr=sds, marker='o', capsize=3, label=method)
        axis.set(title=NAMES[name], xlabel='Ảnh có nhãn mỗi lớp', ylabel='Macro-F1 (%)', ylim=(0, 100), xticks=shots)
        axis.grid(alpha=.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(ROOT / f'output/figures/{NAME}.png', dpi=140)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
