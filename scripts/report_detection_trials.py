"""Publish the 30-trial detection rerun from runs/detection_trials and compare trials 0-4 with the server."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/detection_trials/records.json'
SERVER = ROOT / 'output/reports/detection23_server.json'
METHODS = {'devit': 'DE-ViT', 'yolo_matched': 'YOLO11n, 15 epoch'}


def bootstrap(values, seed=0, draws=10000):
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (draws, len(values))).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    records = json.loads(RUN.read_text(encoding='utf-8'))
    server = {(r['method'], r['trial'], r['shots_per_class']): r
              for r in json.loads(SERVER.read_text(encoding='utf-8'))['per_trial']}
    groups = defaultdict(list)
    for r in records:
        groups[r['method'], r['shots_per_class']].append(r)
    summary, lines = [], [
        '# Detection WBC trên BCCD test, 30 trial', '',
        'Chạy lại trên RTX 4060 Laptop. Cùng giao thức với lượt 5 trial trên server (`configs/detection23.json`): '
        'K ảnh support có đúng K box WBC, YOLO11n khởi tạo chung, 15 epoch, checkpoint cuối; DE-ViT checkpoint gốc với prototype WBC. '
        'Query là toàn bộ 72 ảnh BCCD test (71 WBC). BCCD test đã xem ở lượt trước nên đây là đánh giá bổ sung về độ dao động theo support.', '',
        '## Kết quả', '',
        '| Phương pháp | K | AP50 trung bình ± SD | CI95 bootstrap theo trial | Min–max | AP50-95 | FP / FN ở conf 0,25 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for (method, k), rs in sorted(groups.items()):
        ap50 = 100*np.array([r['ap50'] for r in rs])
        ap = 100*np.array([r['ap50_95'] for r in rs])
        low, high = bootstrap(ap50)
        item = {'method': method, 'shots_per_class': k, 'trials': len(rs),
                'ap50_mean': ap50.mean(), 'ap50_sd': ap50.std(ddof=1), 'ap50_ci95': [low, high],
                'ap50_min': ap50.min(), 'ap50_max': ap50.max(), 'ap50_95_mean': ap.mean(), 'ap50_95_sd': ap.std(ddof=1),
                'fp_mean': float(np.mean([r['fp'] for r in rs])), 'fn_mean': float(np.mean([r['fn'] for r in rs]))}
        summary.append(item)
        lines.append(f'| {METHODS[method]} | {k} | {item["ap50_mean"]:.2f} ± {item["ap50_sd"]:.2f} | {low:.1f}–{high:.1f} | '
                     f'{item["ap50_min"]:.1f}–{item["ap50_max"]:.1f} | {item["ap50_95_mean"]:.2f} ± {item["ap50_95_sd"]:.2f} | '
                     f'{item["fp_mean"]:.1f} / {item["fn_mean"]:.1f} |')

    pairs = defaultdict(list)
    for r in records:
        key = (r['method'], r['trial'], r['shots_per_class'])
        if key in server:
            pairs[r['method'], r['shots_per_class']].append((100*server[key]['ap50'], 100*r['ap50']))
    lines += ['', '## So với server, cùng support trial 0–4', '',
              '| Phương pháp | K | Server AP50 | Local AP50 | Lệch tuyệt đối lớn nhất giữa hai lần chạy |', '|---|---:|---:|---:|---:|']
    comparison = []
    for (method, k), values in sorted(pairs.items()):
        s, l = np.array(values).T
        comparison.append({'method': method, 'shots_per_class': k, 'server_mean': s.mean(), 'local_mean': l.mean(),
                           'max_abs_diff': np.abs(s - l).max()})
        lines.append(f'| {METHODS[method]} | {k} | {s.mean():.2f} | {l.mean():.2f} | {np.abs(s - l).max():.2f} |')
    devit_diff = max(c['max_abs_diff'] for c in comparison if c['method'] == 'devit')
    yolo_diff = max(c['max_abs_diff'] for c in comparison if c['method'] == 'yolo_matched')
    lines += ['', '## Kết luận', '',
              f'- DE-ViT không train nên lặp lại được: lệch tối đa {devit_diff:.2f} điểm AP50 so với server trên cùng support.',
              f'- YOLO few-shot không lặp lại được: cùng support, cùng seed, lệch tới {yolo_diff:.2f} điểm. '
              'Train 15 epoch trên vài ảnh khuếch đại sai khác nhỏ của GPU. Với YOLO full data, AP50 val trùng server tới 10 chữ số, nên đây là bất ổn của chế độ few-shot chứ không phải lỗi port.',
              '- Kết luận chính giữ nguyên: dưới 20 ảnh DE-ViT tốt hơn, ở 20 ảnh YOLO vượt nhưng dao động lớn; lịch train dài (≤100 epoch, chọn theo val) quan trọng hơn số nhãn.', '',
              '## Chạy lại', '', '```powershell',
              '.venv-devit\\Scripts\\python scripts\\run_detection_trials.py',
              '.venv\\Scripts\\python scripts\\report_detection_trials.py', '```', '']
    (ROOT / 'docs/DETECTION_TRIALS_STATUS.md').write_text('\n'.join(lines), encoding='utf-8')
    (ROOT / 'output/reports/detection_trials.json').write_text(json.dumps(
        {'summary': summary, 'server_comparison': comparison, 'records': records}, indent=2, default=float), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
