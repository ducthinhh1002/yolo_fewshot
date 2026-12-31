"""Summarize validation-only factorial ablation and real image transformations."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bloodcells.data import read_manifest
from bloodcells.stain import normalize_reinhard, color_views
from scripts.run_smoke import save_json


def main():
    config = json.loads((ROOT / 'configs/stain_ablation.json').read_text())
    output = ROOT / config['output']
    result = json.loads((output / 'evaluation.json').read_text())
    memory = json.loads((output / 'process_memory.json').read_text())
    reference = json.loads((output / 'reference.json').read_text())
    public_memory = {key: value for key, value in memory.items() if key not in ['pid', 'command', 'host', 'hostname']}
    report = {**result, 'memory': public_memory, 'reference': reference}
    save_json(ROOT / 'output/reports/stain_ablation.json', report)
    names = {'original': 'Ảnh gốc', 'augmentation': '+ Color augmentation', 'reinhard': '+ Reinhard', 'reinhard_augmentation': '+ Reinhard và augmentation'}
    lines = ['# Đối chứng stain normalization và color augmentation', '',
             'Đã hoàn thành bốn cấu hình trên C-NMC validation với cùng 300 support trial và 1/5/10/20-shot. Backbone là DINOv2 pretrained đóng băng, classifier là cosine nearest-prototype, ngưỡng 0,5.', '',
             '## Macro-F1 validation trung bình ± SD', '',
             '| Cấu hình | 1-shot | 5-shot | 10-shot | 20-shot |', '|---|---:|---:|---:|---:|']
    for mode in config['modes']:
        group = [r for r in result['summary'] if r['mode'] == mode]
        lines.append('| ' + names[mode] + ' | ' + ' | '.join(f"{100*r['macro_f1']['mean']:.2f} ± {100*r['macro_f1']['sd']:.2f}%" for r in group) + ' |')
    lines += ['', '## Đối chiếu trên cùng support ở 20-shot', '',
              '| Cấu hình | Chênh F1 với ảnh gốc (điểm %) | Tỷ lệ trial tăng F1 | Sensitivity | Specificity |',
              '|---|---:|---:|---:|---:|']
    for r in result['summary']:
        if r['shots_per_class'] == 20:
            lines.append(f"| {names[r['mode']]} | {100*r['paired_f1_delta']:+.2f} | {100*r['paired_win_fraction']:.1f}% | {100*r['sensitivity']['mean']:.2f}% | {100*r['specificity']['mean']:.2f}% |")
    lines += ['', '## Kiểm tra chuyển giao trong validation', '',
              'Tái dùng phân hoạch development theo bệnh nhân của lượt trước. Chọn chế độ trên 50 trial đầu và 8 bệnh nhân selection; đo lại trên 250 trial và 6 bệnh nhân còn lại. Cả hai nhóm đều thuộc validation đã từng được xem. Các bảng trên dùng toàn bộ validation, bảng dưới dùng phân hoạch development.', '',
              '| Cấu hình, 20-shot | F1 selection | F1 evaluation |', '|---|---:|---:|']
    group20 = [r for r in result['summary'] if r['shots_per_class'] == 20]
    for r in group20:
        lines.append(f"| {names[r['mode']]} | {100*r['selection_f1']:.2f}% | {100*r['evaluation_f1']:.2f}% |")
    chosen = result['selected_mode_by_selection_patients']['20']
    selected = next(r for r in group20 if r['mode'] == chosen)
    baseline = next(r for r in group20 if r['mode'] == 'original')
    delta = 100 * (selected['evaluation_f1'] - baseline['evaluation_f1'])
    lines += ['', f"Chế độ chọn bằng nhóm selection ở 20-shot là **{names[chosen]}**. Trên nhóm evaluation, F1 của chế độ đó đạt {100*selected['evaluation_f1']:.2f}%, chênh {delta:+.2f} điểm phần trăm với ảnh gốc.", '',
              '## Cách thực hiện', '',
              'Reinhard chuyển ảnh sang CIELAB, chuẩn hóa mean/std foreground theo tham chiếu fit từ 3.455 ảnh train. Các ảnh có trọng số bằng nhau khi fit tham chiếu. Nền có max RGB ≤15 được giữ nguyên. Nhãn không tham gia fit tham chiếu. Query chỉ dùng thống kê của chính ảnh đó và tham chiếu train cố định.', '',
              'Color augmentation tạo ảnh gốc và ba view với brightness/contrast/saturation/hue ngẫu nhiên có seed theo sample ID. Trung bình các embedding chuẩn hóa rồi normalize lại tạo một vector support cho mỗi ảnh. Số ảnh có nhãn duy nhất vẫn là K mỗi lớp. Query dùng một view. Đây là augmentation ở bước tạo biểu diễn support với backbone đóng băng.', '',
              'Ở cấu hình kết hợp, Reinhard được áp dụng trước augmentation. Ngân sách tham chiếu màu dùng thêm 3.455 ảnh train không nhãn, ngoài K nhãn của mỗi episode. Mọi cấu hình dùng cùng RGB aspect-pad224 khi đưa vào DINOv2.', '',
              '## Giới hạn và phần tiếp theo', '',
              'C-NMC đã qua xử lý stain ở nguồn nên lợi ích chuẩn hóa bổ sung có thể hạn chế. Reinhard là phép chuyển thống kê màu; kết quả trên dữ liệu này chưa xác nhận hiệu quả cho mọi loại thuốc nhuộm hoặc kính hiển vi. SD thể hiện đổi support trên query lặp, CI bệnh nhân chưa được tính cho chặng này.', '',
              'Phép thử dùng validation phát triển. Test và AML chưa được đọc trong lượt này. Cấu hình SSL, LoRA và ProtoNet learned projection chưa chạy lại cùng phép đổi màu. Chặng tiếp theo có thể kiểm tra cấu hình ứng viên với head-only/ProtoNet/LoRA trên cùng support trước khi cập nhật mô hình chính.', '',
              'Tham khảo công thức chuyển mean/std trong [Reinhard implementation](https://github.com/wanghao14/Stain_Normalization/blob/master/stainNorm_Reinhard.py). Mã trong repo bổ sung foreground mask và tham chiếu nhiều ảnh train.', '']
    (ROOT / 'docs/STAIN_ABLATION_STATUS.md').write_text('\n'.join(lines), encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for mode in config['modes']:
        group = [r for r in result['summary'] if r['mode'] == mode]
        axes[0].plot(config['shots'], [100*r['macro_f1']['mean'] for r in group], marker='o', label=names[mode])
    axes[0].set(title='C-NMC validation, 300 bộ support', xlabel='Ảnh có nhãn mỗi lớp', ylabel='Macro-F1 (%)', xticks=config['shots'])
    axes[0].legend(fontsize=8)
    x = np.arange(4)
    axes[1].bar(x-.18, [100*r['selection_f1'] for r in group20], width=.36, label='Selection')
    axes[1].bar(x+.18, [100*r['evaluation_f1'] for r in group20], width=.36, label='Evaluation')
    axes[1].set(title='20-shot, phân hoạch development theo bệnh nhân', ylabel='Macro-F1 (%)', xticks=x, xticklabels=['Gốc', 'Aug.', 'Reinhard', 'Cả hai'], ylim=(0, 100))
    axes[1].legend()
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(ROOT / 'output/figures/stain_ablation_comparison.png', dpi=160)
    plt.close(fig)

    validation = read_manifest('data/splits/cnmc_val.csv')
    chosen_examples = []
    for label in ['0', '1']:
        chosen_examples.extend([r for r in validation if r['label'] == label][:2])
    fig, axes = plt.subplots(4, 3, figsize=(9, 11))
    for index, row in enumerate(chosen_examples):
        with Image.open(ROOT / row['path']) as image:
            original = image.convert('RGB')
        normalized = normalize_reinhard(original, reference, config['foreground_threshold'], config['lab_std_epsilon'])
        augmented = color_views(normalized, row['sample_id'], config['seed'], config['support_views'])[1]
        for ax, image, title in zip(axes[index], [original, normalized, augmented], ['Ảnh gốc', 'Reinhard', 'Reinhard + view màu']):
            ax.imshow(image)
            ax.set_title(title if index == 0 else '', fontsize=10)
            ax.axis('off')
        axes[index, 0].set_ylabel(f"Nhãn {row['label']}")
    fig.suptitle('Minh họa phép đổi màu trên 4 ảnh validation cố định', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .96), h_pad=1)
    fig.savefig(ROOT / 'output/figures/stain_ablation_examples.png', dpi=140)
    plt.close(fig)
    checks = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_stain_ablation', '-v'], cwd=ROOT, capture_output=True, text=True)
    (output / 'tests.log').write_text(checks.stdout + checks.stderr, encoding='utf-8')
    if checks.returncode:
        raise RuntimeError('Stain ablation checks failed')
    print('Stain ablation report, figures and checks passed', flush=True)


if __name__ == '__main__':
    main()
