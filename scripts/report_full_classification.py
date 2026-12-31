"""Full-label results with validation-selected checkpoints and follow-up test."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_smoke import save_json
from scripts.evaluate_predictions import metrics


def main():
    config = json.loads((ROOT / 'configs/full_classification.json').read_text())
    output = ROOT / config['output']
    methods = ['head_only', 'protonet', 'lora']
    selection = json.loads((output / 'selection.lock.json').read_text())
    metadata = {split: json.loads((output / 'cache' / f'{split}.json').read_text()) for split in ['train', 'val', 'test']}
    train_features = np.load(output / 'cache/train_features.npy')[:, 0]
    train_labels = np.array(metadata['train']['labels'])
    centers = np.stack([train_features[train_labels == label].mean(0) for label in [0, 1]])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    baseline = {}
    for split in ['val', 'test']:
        query = np.load(output / 'cache' / f'{split}_features.npy')[:, 0]
        logits = query @ centers.T
        probabilities = 1 / (1 + np.exp((logits[:, 0] - logits[:, 1]).astype(np.float64)))
        baseline[split] = metrics(metadata[split]['labels'], probabilities)
    results = []
    for method in methods:
        directory = output / method
        training = json.loads((directory / 'training.json').read_text())
        history = json.loads((directory / 'history.json').read_text())
        assert training['train_images'] == 3455 and training['coverage_every_epoch']
        assert all(row['train_images_visited'] == 3455 for row in history)
        assert hashlib.sha256((directory / 'best.pt').read_bytes()).hexdigest() == selection[method]
        probabilities = np.load(directory / 'validation_scores.npy')
        validation = metrics(metadata['val']['labels'], probabilities)
        assert abs(validation['macro_f1'] - training['best_validation_macro_f1']) < 1e-10
        test_scores = np.load(directory / 'test_scores.npy')
        test = metrics(metadata['test']['labels'], test_scores)
        assert np.isfinite(test_scores).all()
        results.append({'method': method, 'training': training, 'validation': validation, 'test': test})
    memories = []
    for path in output.glob('*_memory.json'):
        if path.name in ['cache_memory.json', 'test_cache_memory.json']:
            continue
        memory = json.loads(path.read_text())
        assert memory['returncode'] == 0 and not memory['limit_breached'] and memory['samples'] > 0
        public = {key: value for key, value in memory.items() if key not in ['pid', 'command', 'host', 'hostname']}
        memories.append({'stage': path.stem, **public})
    report = {
        'status': 'passed', 'train_images': 3455, 'validation_images': 3554, 'test_images': 3548,
        'supervision': 'All retained C-NMC train labels, one seed',
        'preprocessing': 'Train-fit foreground CIELAB Reinhard, four train color views; single query view',
        'threshold': .5, 'config': config, 'results': results, 'full_train_cosine_baseline': baseline,
        'selection_checkpoint_sha256': selection, 'memory': memories,
        'test_scope': 'Exploratory follow-up on previously inspected C-NMC held-out fold',
        'limitations': ['One seed per learned model, full train labels.', 'Both labeled data budget and adaptation recipe differ from earlier few-shot results.', 'LoRA Q/V last4 blocks rank8, trainable linear head. ProtoNet learned residual projection with disjoint per-batch support/query training.', 'Test previously inspected; all checkpoints selected on validation before follow-up test.'],
    }
    verification_path = output / 'checkpoint_verification.json'
    if verification_path.exists():
        report['checkpoint_verification'] = json.loads(verification_path.read_text())
    save_json(ROOT / 'output/reports/full_classification.json', report)
    labels = {'head_only': 'Classifier head', 'protonet': 'ProtoNet projection', 'lora': 'LoRA 4 block cuối + head'}
    lines = ['# Classification với toàn bộ tập train', '',
             'Các lượt học có giám sát từ chặng này dùng toàn bộ ảnh train theo yêu cầu. Lượt hiện tại dùng 3.455 ảnh C-NMC train, 3.554 validation và 3.548 ảnh test held-out. Tập train chứa cả hai lớp, mỗi epoch đi qua đủ mọi ảnh.', '',
             '## Kết quả', '', '| Phương pháp | Macro-F1 validation | Macro-F1 test bổ sung | Sensitivity test | Specificity test |', '|---|---:|---:|---:|---:|']
    lines.append(f"| Cosine prototype, đủ train | {100*baseline['val']['macro_f1']:.2f}% | {100*baseline['test']['macro_f1']:.2f}% | {100*baseline['test']['sensitivity']:.2f}% | {100*baseline['test']['specificity']:.2f}% |")
    for row in results:
        lines.append(f"| {labels[row['method']]} | {100*row['validation']['macro_f1']:.2f}% | {100*row['test']['macro_f1']:.2f}% | {100*row['test']['sensitivity']:.2f}% | {100*row['test']['specificity']:.2f}% |")
    lines += ['', '## Huấn luyện', '',
              'Reinhard dùng tham chiếu fit từ ảnh train của lượt ablation. Mỗi ảnh train có bốn view màu, gồm gốc sau chuẩn hóa và ba view augmentation cố định theo sample ID. Mỗi epoch chọn một view ngẫu nhiên cho từng ảnh. Query dùng một view chuẩn hóa. DINOv2 khởi tạo pretrained revision đã pin.', '',
              'Classifier head học trên embedding đóng băng. ProtoNet học residual projection384→256→384 với cross-entropy có trọng số lớp; từng minibatch làm query, support lấy từ các ảnh train khác với32 ảnh mỗi lớp. Mọi ảnh train xuất hiện làm query mỗi epoch. Khi đánh giá, prototype được tính từ toàn bộ ảnh train qua projection đã học.', '',
              'LoRA rank8, alpha16, Q/V ở bốn block cuối, cùng linear classifier head. Prefix tám block đầu và các tham số gốc được đóng băng. Cache prefix float32 kiểm tra forward parity trước khi dùng. Đây là cấu hình thích nghi mạnh hơn rank4/1block của các lượt few-shot trước.', '',
              'Các nhánh dùng class-weighted cross-entropy, AdamW, cosine LR schedule, tối đa80 epoch và patience15. Checkpoint chọn bằng macro-F1 validation ở ngưỡng0,5, sau đó khóa hash cả ba checkpoint trước khi trích đặc trưng và đánh giá test bổ sung.', '',
              '| Phương pháp | Epoch đã chạy | Epoch chọn | Số ảnh train/epoch |', '|---|---:|---:|---:|']
    for row in results:
        t = row['training']
        lines.append(f"| {labels[row['method']]} | {t['epochs_completed']} | {t['best_epoch']} | {t['train_images']} |")
    lines += ['', '## Phạm vi số liệu', '',
              'Kết quả này là full-supervised classification, một seed cho mỗi phương pháp. Các bảng few-shot cũ giữ lại để mô tả ảnh hưởng của ngân sách nhãn. Không gán mức chênh lệch chỉ cho tiền xử lý màu vì lượt này đồng thời tăng dữ liệu có nhãn, thời gian train và số block LoRA.', '',
              'AP50 hơn90% ở các lượt YOLO là metric phát hiện WBC. Bảng hiện tại đo macro-F1 phân loại ảnh tế bào. BCCD và C-NMC khác bài toán và dữ liệu. C-NMC test đã từng được xem ở các lượt trước, nên đánh giá mới được ghi là follow-up exploratory. Validation là cơ sở chọn checkpoint.', '',
              'Checkpoint nằm trong `runs/full_classification/{head_only,protonet,lora}/best.pt`. Toàn bộ feature/prefix cache và trọng số giữ ngoài Git. Báo cáo JSON có confusion matrix, AUROC/AUPRC, checkpoint hashes và số liệu bộ nhớ của từng bước.', '']
    if verification_path.exists():
        verified = report['checkpoint_verification']
        lines += [f"Checkpoint LoRA đã được nạp lại vào model đầy đủ và dự đoán từ {verified['images']} ảnh validation gốc. Sai số lớn nhất so với dự đoán cached pipeline là {verified['raw_image_full_model_vs_cached_prediction_max_abs']:.8f}. Adapter B có {verified['nonzero_adapter_b']} phần tử khác0.", '']
    (ROOT / 'docs/FULL_CLASSIFICATION_STATUS.md').write_text('\n'.join(lines), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for row in results:
        history = json.loads((output / row['method'] / 'history.json').read_text())
        axes[0].plot([r['epoch'] for r in history], [100*r['macro_f1'] for r in history], label=labels[row['method']])
    axes[0].set(title='Học trên đủ 3.455 ảnh train', xlabel='Epoch', ylabel='Macro-F1 validation (%)', ylim=(0, 100))
    axes[0].legend(fontsize=8)
    x = np.arange(4)
    val_values = [baseline['val']['macro_f1']] + [r['validation']['macro_f1'] for r in results]
    test_values = [baseline['test']['macro_f1']] + [r['test']['macro_f1'] for r in results]
    axes[1].bar(x-.18, np.array(val_values)*100, width=.36, label='Validation')
    axes[1].bar(x+.18, np.array(test_values)*100, width=.36, label='Test bổ sung')
    axes[1].set(title='Classification, đầy đủ nhãn train', xticks=x, xticklabels=['Cosine', 'Head', 'ProtoNet', 'LoRA'], ylabel='Macro-F1 (%)', ylim=(0, 100))
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(ROOT / 'output/figures/full_classification.png', dpi=160)
    plt.close(fig)
    checks = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_full_classification', '-v'], cwd=ROOT, capture_output=True, text=True)
    (output / 'tests.log').write_text(checks.stdout + checks.stderr, encoding='utf-8')
    if checks.returncode:
        raise RuntimeError('Full-classification artifact checks failed')
    print('Full-data classification report and checks passed', flush=True)


if __name__ == '__main__':
    main()
