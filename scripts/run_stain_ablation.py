"""Four-way stain/color ablation on paired validation episodes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_smoke import save_json
from bloodcells.data import read_manifest


def configuration():
    return json.loads((ROOT / 'configs/stain_ablation.json').read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(config, output):
    output.mkdir(parents=True, exist_ok=True)
    sources = ['configs/stain_ablation.json', 'scripts/run_stain_ablation.py', 'bloodcells/stain.py', 'bloodcells/data.py', 'data/splits/cnmc_train.csv', 'data/splits/cnmc_val.csv', 'data/episodes/classification.jsonl']
    lock = {name: sha256(ROOT / name) for name in sources}
    lock_path = output / 'protocol.lock.json'
    if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
        raise ValueError('Ablation inputs changed. Use a new output directory.')
    save_json(lock_path, lock)
    train = read_manifest('data/splits/cnmc_train.csv')
    val = read_manifest('data/splits/cnmc_val.csv')
    assert len(train) == 3455 and len(val) == 3554
    assert not {r['patient_id'] for r in train} & {r['patient_id'] for r in val}
    assert not {r['pixel_sha256'] for r in train} & {r['pixel_sha256'] for r in val}


def fit_reference(config, output):
    import numpy as np
    from PIL import Image
    from bloodcells.stain import foreground_statistics
    path = output / 'reference.json'
    if path.exists():
        return json.loads(path.read_text())
    rows = read_manifest('data/splits/cnmc_train.csv')
    means, stds, skipped = [], [], []
    for row in rows:
        with Image.open(ROOT / row['path']) as image:
            _, _, _, stats = foreground_statistics(image, config['foreground_threshold'])
        if stats is None:
            skipped.append(row['sample_id'])
            continue
        mean, std = stats
        means.append(mean)
        stds.append(std)
    if not means:
        raise ValueError('No foreground pixels found in reference training images')
    reference = {
        'mean_lab': np.mean(means, axis=0).tolist(),
        'std_lab': np.mean(stds, axis=0).tolist(),
        'fit_split': 'cnmc_train',
        'sample_ids': [r['sample_id'] for r in rows],
        'images_used': len(means),
        'skipped_empty_foreground': skipped,
        'aggregation': 'Equal image weight, average of per-image foreground channel means and standard deviations',
        'labels_used': False,
    }
    save_json(path, reference)
    print('CIELAB reference fitted on training images:', len(means), flush=True)
    return reference


def run_features(config, output):
    import numpy as np
    import torch
    import setproctitle
    from PIL import Image
    from torch.nn import functional as F
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoModel, AutoImageProcessor
    from bloodcells.data import classification_tensor
    from bloodcells.stain import normalize_reinhard, color_views
    from scripts.run_smoke import gpu_budget, gpu_stats

    setproctitle.setproctitle(config['process_name'])
    gpu_budget(config)
    torch.manual_seed(config['seed'])
    reference = fit_reference(config, output)
    processor = AutoImageProcessor.from_pretrained(config['model'], revision=config['revision'], local_files_only=True)
    model = AutoModel.from_pretrained(config['model'], revision=config['revision'], local_files_only=True, attn_implementation='sdpa').cuda().eval()

    class FeatureDataset(Dataset):
        def __init__(self, rows, mode, split):
            self.rows, self.mode, self.split = rows, mode, split

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            with Image.open(ROOT / row['path']) as image:
                image = image.convert('RGB')
            if 'reinhard' in self.mode:
                image = normalize_reinhard(image, reference, config['foreground_threshold'], config['lab_std_epsilon'])
            images = [image]
            if 'augmentation' in self.mode and self.split == 'train':
                images = color_views(image, row['sample_id'], config['seed'], config['support_views'])
            return torch.stack([classification_tensor(view, mean=processor.image_mean, std=processor.image_std) for view in images])

    for mode in config['modes']:
        directory = output / mode
        directory.mkdir(parents=True, exist_ok=True)
        for split in ['train', 'val']:
            rows = read_manifest(f'data/splits/cnmc_{split}.csv')
            destination = directory / f'{split}_features.npz'
            if destination.exists():
                continue
            # Query preprocessing is identical within each normalization pair.
            parent_mode = {'augmentation': 'original', 'reinhard_augmentation': 'reinhard'}.get(mode)
            if split == 'val' and parent_mode:
                import shutil
                shutil.copy2(output / parent_mode / 'val_features.npz', destination)
                continue
            dataset = FeatureDataset(rows, mode, split)
            loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=False, num_workers=config['workers'])
            values = []
            with torch.inference_mode():
                for batch in loader:
                    batch_size, views = batch.shape[:2]
                    encoded = model(pixel_values=batch.flatten(0, 1).cuda()).last_hidden_state[:, 0].float()
                    encoded = F.normalize(encoded, dim=-1).reshape(batch_size, views, -1)
                    values.append(F.normalize(encoded.mean(dim=1), dim=-1).cpu().numpy())
            features = np.concatenate(values)
            assert features.shape == (len(rows), 384) and np.isfinite(features).all()
            temporary = directory / f'{split}_features.partial.npz'
            np.savez_compressed(temporary, features=features, sample_ids=np.array([r['sample_id'] for r in rows]), labels=np.array([int(r['label']) for r in rows]))
            temporary.replace(destination)
            print('Features complete:', mode, split, len(rows), flush=True)
    save_json(output / 'features_memory.json', gpu_stats())


def evaluate(config, output):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from scripts.evaluate_predictions import metrics
    from scripts.run_week28_quality import partitions, f1
    threadpool_limits(limits=4)
    episodes = [json.loads(s) for s in (ROOT / 'data/episodes/classification.jsonl').read_text().splitlines()]
    episodes = [e for e in episodes if e['trial'] < config['trials']]
    validation = read_manifest('data/splits/cnmc_val.csv')
    selection, partition = partitions(validation)
    save_json(output / 'development_partition.json', {**partition, 'selection_trials': list(range(50)), 'evaluation_trials': list(range(50, 300)), 'note': 'Reused development split of previously inspected validation'})
    summary, records, diagnostics = [], [], {}
    baseline_scores = None
    for mode in config['modes']:
        directory = output / mode
        with np.load(directory / 'train_features.npz') as archive:
            train = {key: archive[key] for key in archive.files}
        with np.load(directory / 'val_features.npz') as archive:
            val = {key: archive[key] for key in archive.files}
        assert val['sample_ids'].tolist() == [r['sample_id'] for r in validation]
        index = {sample: i for i, sample in enumerate(train['sample_ids'])}
        probabilities = []
        for episode in episodes:
            k = episode['shots_per_class']
            ix = [index[s] for s in episode['support_ids']]
            support, labels = train['features'][ix], train['labels'][ix]
            assert (labels[:k] == 0).all() and (labels[k:] == 1).all()
            centers = np.stack([support[labels == label].mean(0) for label in [0, 1]])
            centers /= np.linalg.norm(centers, axis=1, keepdims=True)
            logits = val['features'] @ centers.T
            p = 1 / (1 + np.exp((logits[:, 0] - logits[:, 1]).astype(np.float64)))
            probabilities.append(p)
            records.append({'mode': mode, 'trial': episode['trial'], 'shots_per_class': k, **metrics(val['labels'], p)})
        probabilities = np.stack(probabilities)
        if mode == 'original':
            baseline_scores = probabilities
        episode_keys = np.array([[e['trial'], e['shots_per_class']] for e in episodes])
        np.savez_compressed(directory / 'validation_scores.npz', scores=probabilities, episodes=episode_keys, sample_ids=val['sample_ids'], labels=val['labels'])
        for k in config['shots']:
            subset = [r for r in records if r['mode'] == mode and r['shots_per_class'] == k]
            ix = episode_keys[:, 1] == k
            raw_f1 = f1(val['labels'], probabilities[ix])
            baseline_f1 = f1(val['labels'], baseline_scores[ix])
            choose = ix & (episode_keys[:, 0] < 50)
            held = ix & (episode_keys[:, 0] >= 50)
            summary.append({
                'mode': mode, 'shots_per_class': k, 'trials': len(subset),
                **{name: {'mean': float(np.mean([r[name] for r in subset])), 'sd': float(np.std([r[name] for r in subset], ddof=1))} for name in ['macro_f1', 'sensitivity', 'specificity', 'auroc', 'auprc']},
                'paired_f1_delta': float((raw_f1 - baseline_f1).mean()),
                'paired_win_fraction': float((raw_f1 > baseline_f1).mean()),
                'selection_f1': float(f1(val['labels'][selection], probabilities[choose][:, selection]).mean()),
                'evaluation_f1': float(f1(val['labels'][~selection], probabilities[held][:, ~selection]).mean()),
            })
        ix20 = episode_keys[:, 1] == 20
        error_rate = ((probabilities[ix20] >= .5) != val['labels']).mean(0)
        order = np.argsort(-error_rate, kind='stable')[:20]
        diagnostics[mode] = [{'sample_id': validation[i]['sample_id'], 'label': int(val['labels'][i]), 'patient_id': validation[i]['patient_id'], 'error_frequency': float(error_rate[i])} for i in order]
        print('Paired validation evaluation complete:', mode, flush=True)
    chosen = {str(k): max([r for r in summary if r['shots_per_class'] == k], key=lambda r: r['selection_f1'])['mode'] for k in config['shots']}
    result = {'status': 'passed', 'config': config, 'summary': summary, 'selected_mode_by_selection_patients': chosen, 'test_used': False, 'external_used': False, 'evaluation_scope': 'Frozen DINOv2 cosine prototype; support color-view embedding aggregation', 'reference_unlabeled_train_budget': 3455, 'worst_errors20shot': diagnostics, 'protocol': json.loads((output / 'protocol.lock.json').read_text())}
    save_json(output / 'evaluation.json', result)
    save_json(output / 'per_trial.json', records)


def main():
    config = configuration()
    output = ROOT / config['output']
    prepare(config, output)
    save_json(output / 'status.json', {'status': 'running', 'test_used': False})
    try:
        subprocess.run([sys.executable, 'scripts/monitor_remote_job.py', '--output', str(output / 'process_memory.json'), '--', sys.executable, 'scripts/run_stain_ablation.py', '--features'], cwd=ROOT, check=True)
        evaluate(config, output)
        subprocess.run([sys.executable, 'scripts/report_stain_ablation.py'], cwd=ROOT, check=True)
        save_json(output / 'status.json', {'status': 'passed', 'test_used': False})
    except Exception as error:
        save_json(output / 'status.json', {'status': 'failed', 'error': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', action='store_true')
    args = parser.parse_args()
    if args.features:
        run_features(configuration(), ROOT / configuration()['output'])
    else:
        main()
