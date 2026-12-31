"""Local-GPU cross-source rerun: corrected stain mask, colour ablation, label-budget curve.

Stages are resumable and run in this order:
  train     cache C-NMC train/val per preprocessing family, train arm x seed x method
  evaluate  hash-lock every checkpoint, then C-NMC test and AML inference
  curve     300 nested support trials for K = 1..400
"""
import argparse
import ctypes
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from bloodcells.adaptation import EpisodicProjection, proto_logits
from bloodcells.data import read_manifest, classification_tensor
from bloodcells.segment import isolate_cell, crop_to_cell
from bloodcells.stain import foreground_statistics, normalize_reinhard, color_views
from scripts.evaluate_predictions import metrics
from scripts.prepare_data import sample_patient_balanced
from scripts.report_final23 import patient_bootstrap
from scripts.run_full_classification import install_lora, encode_tokens, class_centers, read_tokens

options = argparse.ArgumentParser(add_help=False)
options.add_argument('--config', default='configs/local_crosssource.json')
CONFIG_PATH = options.parse_known_args()[0].config
CONFIG = json.loads((ROOT / CONFIG_PATH).read_text(encoding='utf-8'))
RECIPE = json.loads((ROOT / CONFIG['training']).read_text(encoding='utf-8'))
OUT = ROOT / CONFIG['output']
METHODS = ['head_only', 'protonet', 'lora']


class PowerStatus(ctypes.Structure):
    _fields_ = [('ac', ctypes.c_byte), ('flag', ctypes.c_byte), ('percent', ctypes.c_ubyte),
                ('saver', ctypes.c_byte), ('life', ctypes.c_ulong), ('full', ctypes.c_ulong)]


def check_battery():
    """Stop cleanly on battery; completed models and evaluation tasks are resumed next run."""
    if sys.platform != 'win32':
        return
    status = PowerStatus()
    if (ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status.ac == 0
            and status.percent <= CONFIG['min_battery_percent']):
        raise SystemExit(f'On battery at {status.percent}%: stopped. Plug in and run the same command to resume.')


def model_jobs():
    lora = {(arm, seed) for arm, seed in CONFIG['lora_runs']}
    return [(arm, method, seed) for arm in CONFIG['arms'] for seed in CONFIG['seeds'] for method in METHODS
            if method != 'lora' or (arm, seed) in lora]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_rows(split):
    return read_manifest('data/splits/aml_external_test.csv' if split == 'aml' else f'data/splits/cnmc_{split}.csv')


def labels_of(split):
    return np.array([int(row['label']) for row in split_rows(split)])


def open_rgb(row):
    with Image.open(ROOT / row['path']) as image:
        return image.convert('RGB')


def stain_reference():
    """Refit on train and require agreement with the published reference."""
    path = OUT / 'reference.json'
    if path.exists():
        return load(path)
    with ThreadPoolExecutor(CONFIG['threads']) as pool:
        stats = list(pool.map(lambda row: foreground_statistics(open_rgb(row))[3], split_rows('train')))
    reference = {key: np.mean([s[i] for s in stats], axis=0).tolist() for i, key in enumerate(['mean_lab', 'std_lab'])}
    published = load(ROOT / 'output/reports/stain_ablation.json')['reference']
    difference = max(abs(a-b) for key in reference for a, b in zip(reference[key], published[key]))
    if difference > 1e-3:
        raise ValueError(f'Stain reference does not reproduce: {difference}')
    reference.update(fit_split='cnmc_train', labels_used=False, max_abs_difference_from_published=difference)
    save(path, reference)
    return reference


def preprocess(image, variant, reference):
    found = True
    if variant.startswith('segmented'):
        image, found = isolate_cell(image)
    if 'reinhard' in variant or variant == 'crop':
        image = normalize_reinhard(image, reference)
    if variant.endswith('crop'):
        image = crop_to_cell(image)
    return image, found


def backbone():
    from transformers import AutoModel, AutoImageProcessor
    kwargs = {'revision': CONFIG['revision'], 'local_files_only': True}
    processor = AutoImageProcessor.from_pretrained(CONFIG['model'], **kwargs)
    model = AutoModel.from_pretrained(CONFIG['model'], attn_implementation='sdpa', **kwargs)
    return processor, model.cuda().eval().requires_grad_(False)


def batches(split, variant, reference, processor, views=1):
    """Threads, not DataLoader workers: spawned workers each commit over 1 GB on Windows."""
    rows = split_rows(split)

    def one(row):
        image, found = preprocess(open_rgb(row), variant, reference)
        images = color_views(image, row['sample_id'], CONFIG['view_seed'], views) if views > 1 else [image]
        tensors = [classification_tensor(i, mean=processor.image_mean, std=processor.image_std) for i in images]
        return torch.stack(tensors), found

    size = max(1, CONFIG['cache_batch'] // views)
    with ThreadPoolExecutor(CONFIG['threads']) as pool:
        for offset in range(0, len(rows), size):
            check_battery()
            values = list(pool.map(one, rows[offset:offset+size]))
            yield offset, torch.stack([v[0] for v in values]), sum(not v[1] for v in values)


def prefix_and_features(model, pixels):
    captured = {}
    hook = model.encoder.layer[-RECIPE['lora_blocks']].register_forward_pre_hook(
        lambda module, args: captured.update(tokens=args[0].detach()))
    features = F.normalize(model(pixel_values=pixels.cuda()).last_hidden_state[:, 0].float(), dim=-1)
    hook.remove()
    return captured['tokens'], features


def cache_family(family, reference, processor, model, need_tokens):
    folder = OUT / 'cache' / family
    folder.mkdir(parents=True, exist_ok=True)
    for split in ['train', 'val']:
        marker = folder / f'{split}.json'
        if marker.exists() and (not need_tokens or (folder / f'{split}_tokens.npy').exists()):
            continue
        views = RECIPE['train_views'] if split == 'train' else 1
        count = len(split_rows(split))
        features = np.empty((count, views, 384), 'float32')
        tokens = None
        if need_tokens:
            tokens = np.lib.format.open_memmap(folder / f'{split}_tokens.npy', mode='w+', dtype='float32',
                                               shape=(count, views, 257, 384))
        start = time.monotonic()
        with torch.inference_mode():
            for offset, pixels, _ in batches(split, family, reference, processor, views):
                prefix, feature = prefix_and_features(model, pixels.flatten(0, 1))
                end = offset + len(pixels)
                if need_tokens:
                    tokens[offset:end] = prefix.reshape(len(pixels), views, 257, 384).cpu().numpy()
                features[offset:end] = feature.reshape(len(pixels), views, 384).cpu().numpy()
        if need_tokens:
            tokens.flush()
        del tokens
        np.save(folder / f'{split}_features.npy', features)
        save(marker, {'images': count, 'views': views, 'seconds': time.monotonic()-start})
        print(f'cache {family}/{split}: {time.monotonic()-start:.0f}s', flush=True)


def train_one(arm, method, seed, model):
    """Same recipe and RNG order as run_full_classification.train_branch."""
    spec = CONFIG['arms'][arm]
    output = OUT / 'models' / arm / str(seed) / method
    output.mkdir(parents=True, exist_ok=True)
    folder = OUT / 'cache' / spec['family']
    torch.manual_seed(seed)
    features = torch.from_numpy(np.load(folder / 'train_features.npy')).cuda()
    query = torch.from_numpy(np.load(folder / 'val_features.npy')[:, 0]).cuda()
    tokens = {s: np.load(folder / f'{s}_tokens.npy', mmap_mode='r') for s in ['train', 'val']} if method == 'lora' else None
    labels = torch.tensor(labels_of('train'), device='cuda')
    val_labels = labels_of('val')
    original = features[:, 0]
    head = nn.Linear(384, 2).cuda()
    with torch.no_grad():
        head.weight.copy_(10 * class_centers(original, labels))
        head.bias.zero_()
    projection = EpisodicProjection(hidden=RECIPE['projection_hidden']).cuda()
    blocks = norm = None
    if method == 'lora':
        blocks, norm = install_lora(model, RECIPE)
        groups = [{'params': [p for p in blocks.parameters() if p.requires_grad], 'lr': RECIPE['lora_lr']},
                  {'params': head.parameters(), 'lr': RECIPE['head_lr']}]
    elif method == 'protonet':
        groups = [{'params': projection.parameters(), 'lr': RECIPE['projection_lr']}]
    else:
        groups = [{'params': head.parameters(), 'lr': RECIPE['head_lr']}]
    optimizer = torch.optim.AdamW(groups, weight_decay=RECIPE['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=RECIPE['epochs'], eta_min=1e-6)
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    weights = len(labels) / (2 * torch.bincount(labels).float())
    pool = [torch.where(labels == label)[0] for label in [0, 1]]
    size = RECIPE['token_batch_size'] if method == 'lora' else RECIPE['batch_size']
    modules = [m for m in [head, projection, blocks] if m is not None]
    best, best_epoch, history = -1., 0, []
    start = time.monotonic()
    for epoch in range(1, RECIPE['epochs']+1):
        check_battery()
        order = torch.randperm(len(labels), device='cuda')
        for module in modules:
            module.train()
        total = 0.
        for offset in range(0, len(order), size):
            index = order[offset:offset+size]
            views = torch.randint(RECIPE['train_views'], (len(index),), device='cuda')
            if not spec['augmentation']:
                views = torch.zeros_like(views)
            optimizer.zero_grad(set_to_none=True)
            if method == 'lora':
                logits = head(encode_tokens(blocks, norm, read_tokens(tokens['train'], index.cpu().numpy(), views.cpu().numpy())))
            elif method == 'protonet':
                support = []
                for label in [0, 1]:
                    available = pool[label][~torch.isin(pool[label], index)]
                    support.append(available[torch.randperm(len(available), device='cuda')[:RECIPE['prototype_support_per_class']]])
                support = torch.cat(support)
                logits = proto_logits(projection(original[support]), labels[support], projection(features[index, views]), scale=10)
            else:
                logits = head(features[index, views])
            loss = F.cross_entropy(logits, labels[index], weight=weights)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 3.)
            optimizer.step()
            total += float(loss.detach()) * len(index)
        for module in modules:
            module.eval()
        with torch.inference_mode():
            if method == 'lora':
                chunks = []
                for offset in range(0, len(query), RECIPE['query_batch_size']):
                    ix = np.arange(offset, min(offset+RECIPE['query_batch_size'], len(query)))
                    chunks.append(head(encode_tokens(blocks, norm, read_tokens(tokens['val'], ix, np.zeros_like(ix)))).softmax(-1)[:, 1])
                probability = torch.cat(chunks).cpu().numpy()
            elif method == 'protonet':
                probability = proto_logits(projection(original), labels, projection(query), scale=10).softmax(-1)[:, 1].cpu().numpy()
            else:
                probability = head(query).softmax(-1)[:, 1].cpu().numpy()
        result = metrics(val_labels, probability)
        history.append({'epoch': epoch, 'loss': total/len(labels), **result})
        if result['macro_f1'] > best:
            best, best_epoch = result['macro_f1'], epoch
            state = {'head': head.state_dict(), 'projection': projection.state_dict(), 'epoch': epoch}
            if blocks is not None:
                state['adapters'] = {n: p.detach().cpu().clone() for n, p in blocks.named_parameters() if p.requires_grad}
            torch.save(state, output / 'best.partial.pt')
            (output / 'best.partial.pt').replace(output / 'best.pt')
            np.save(output / 'val_scores.npy', probability)
        scheduler.step()
        if epoch - best_epoch >= RECIPE['patience']:
            break
    save(output / 'history.json', history)
    save(output / 'training.json', {'best_epoch': best_epoch, 'epochs': epoch, 'seconds': time.monotonic()-start,
                                    'validation': history[best_epoch-1], 'sha256': digest(output / 'best.pt'),
                                    'peak_reserved_gib': torch.cuda.max_memory_reserved()/1024**3})
    print(f'{arm:18} {seed} {method:9} val={best:.4f} epoch={best_epoch}/{epoch} {time.monotonic()-start:.0f}s', flush=True)


def train():
    reference = stain_reference()
    processor, model = backbone()
    for family in ['reinhard', 'raw', 'crop']:
        jobs = [job for job in model_jobs() if CONFIG['arms'][job[0]]['family'] == family]
        pending = [(a, m, s) for a, m, s in jobs if not (OUT / 'models' / a / str(s) / m / 'training.json').exists()]
        if not pending:
            continue
        need_tokens = any(method == 'lora' for _, method, _ in pending)
        cache_family(family, reference, processor, model, need_tokens)
        for job in pending:
            train_one(*job, model)
        # About 7 GB per family, regenerated in minutes when needed.
        for split in ['train', 'val']:
            (OUT / 'cache' / family / f'{split}_tokens.npy').unlink(missing_ok=True)


def lock_protocol():
    sources = [CONFIG_PATH, CONFIG['training'], 'scripts/run_local_crosssource.py',
               'bloodcells/segment.py', 'bloodcells/stain.py', 'bloodcells/data.py', 'bloodcells/adaptation.py',
               'data/splits/cnmc_train.csv', 'data/splits/cnmc_val.csv', 'data/splits/cnmc_test.csv',
               'data/splits/aml_external_test.csv']
    value = {'sources': {p: digest(ROOT / p) for p in sources},
             'checkpoints': {f'{a}/{s}/{m}': digest(OUT / 'models' / a / str(s) / m / 'best.pt')
                             for a, m, s in model_jobs()}}
    path = OUT / 'protocol.lock.json'
    if path.exists() and load(path) != value:
        raise ValueError('Protocol changed after test access; use a new output directory')
    save(path, value)


def cosine_centres(arm, labels):
    spec = CONFIG['arms'][arm]
    features = torch.from_numpy(np.load(OUT / 'cache' / spec['family'] / 'train_features.npy')).cuda()
    support = F.normalize(features.mean(1), dim=-1) if spec['augmentation'] else features[:, 0]
    return support, class_centers(support, labels)


def size_baseline():
    """Control: geometry of the cell mask only, no colour, texture or deep features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def describe(split):
        def one(row):
            image = open_rgb(row)
            if split == 'aml':
                image, _ = isolate_cell(image)
            mask = np.asarray(image).max(-1) > 15
            ys, xs = np.nonzero(mask)
            return [mask.mean(), np.sqrt(mask.mean()), np.ptp(ys), np.ptp(xs)]
        with ThreadPoolExecutor(CONFIG['threads']) as pool:
            return np.array(list(pool.map(one, split_rows(split))))

    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000))
    model.fit(describe('train'), labels_of('train'))
    result = {}
    for split in ['val', 'test', 'aml']:
        probability = model.predict_proba(describe(split))[:, 1]
        result[split] = metrics(labels_of(split), probability)
        if split != 'aml':
            result[split]['patient_ci95'] = patient_bootstrap(split_rows(split), labels_of(split), probability)
    return result


def evaluate():
    lock_protocol()
    reference = stain_reference()
    processor, model = backbone()
    train_labels = torch.tensor(labels_of('train'), device='cuda')
    records, failures = [], {}
    jobs = set(model_jobs())

    def record(arm, method, seed, split, variant, probability):
        truth = labels_of(split)
        row = {'arm': arm, 'method': method, 'seed': seed, 'split': split, 'variant': variant, **metrics(truth, probability)}
        if split != 'aml':
            row['patient_ci95'] = patient_bootstrap(split_rows(split), truth, probability)
        records.append(row)
        if split == 'aml' or method == 'lora':
            print(f'{split:4} {variant:24} {arm:18} {method:9} {seed} f1={row["macro_f1"]:.4f} '
                  f'se={row["sensitivity"]:.3f} sp={row["specificity"]:.3f} auc={row["auroc"]:.3f}', flush=True)

    for arm, spec in CONFIG['arms'].items():
        _, centres = cosine_centres(arm, train_labels)
        query = torch.from_numpy(np.load(OUT / 'cache' / spec['family'] / 'val_features.npy')[:, 0]).cuda()
        record(arm, 'cosine', None, 'val', spec['family'], (query @ centres.T).softmax(-1)[:, 1].cpu().numpy())
        for seed in CONFIG['seeds']:
            for method in [m for m in METHODS if (arm, m, seed) in jobs]:
                record(arm, method, seed, 'val', spec['family'], np.load(OUT / 'models' / arm / str(seed) / method / 'val_scores.npy'))

    # Primary comparison first, in case the battery guard interrupts.
    tasks = [('aml', 'segmented_reinhard'), ('aml', 'whole_reinhard'), ('test', 'reinhard'), ('aml', 'natural'),
             ('aml', 'segmented'), ('test', 'raw'), ('aml', 'segmented_reinhard_crop'), ('test', 'crop')]
    (OUT / 'features').mkdir(exist_ok=True)
    (OUT / 'scores').mkdir(exist_ok=True)
    for split, variant in tasks:
        marker = OUT / 'tasks' / f'{split}_{variant}.json'
        if marker.exists():
            done = load(marker)
            records.extend(done['records'])
            failures[f'{split}/{variant}'] = done['failures']
            continue
        first = len(records)
        arms = [a for a, s in CONFIG['arms'].items() if (variant in s['aml'] if split == 'aml' else variant == s['family'])]
        members, scores = {}, {}
        for arm in arms:
            for seed in [s for s in CONFIG['seeds'] if (arm, 'lora', s) in jobs]:
                path = OUT / 'models' / arm / str(seed) / 'lora'
                state = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
                blocks, norm = install_lora(model, RECIPE)
                expected = {n for n, p in blocks.named_parameters() if p.requires_grad}
                if expected != set(state['adapters']):
                    raise ValueError('Incomplete adapter')
                with torch.no_grad():
                    for name, parameter in blocks.named_parameters():
                        if name in state['adapters']:
                            parameter.copy_(state['adapters'][name])
                head = nn.Linear(384, 2).cuda()
                head.load_state_dict(state['head'])
                members[arm, seed] = blocks.eval(), norm, head
                scores[arm, seed] = []
        collected, missing = [], 0
        with torch.inference_mode():
            for _, pixels, failed in batches(split, variant, reference, processor):
                tokens, feature = prefix_and_features(model, pixels[:, 0])
                collected.append(feature)
                missing += failed
                for key, (blocks, norm, head) in members.items():
                    scores[key].append(head(encode_tokens(blocks, norm, tokens)).softmax(-1)[:, 1].cpu())
            query = torch.cat(collected)
            failures[f'{split}/{variant}'] = missing
            np.save(OUT / 'features' / f'{split}_{variant}.npy', query.cpu().numpy())
            for arm in arms:
                _, centres = cosine_centres(arm, train_labels)
                original = torch.from_numpy(np.load(OUT / 'cache' / CONFIG['arms'][arm]['family'] / 'train_features.npy')[:, 0]).cuda()
                output = [('cosine', None, (query @ centres.T).softmax(-1)[:, 1].cpu().numpy())]
                for seed in CONFIG['seeds']:
                    for method in ['head_only', 'protonet']:
                        state = torch.load(OUT / 'models' / arm / str(seed) / method / 'best.pt', map_location='cuda', weights_only=True)
                        if method == 'head_only':
                            head = nn.Linear(384, 2).cuda()
                            head.load_state_dict(state['head'])
                            logits = head(query)
                        else:
                            projection = EpisodicProjection(hidden=RECIPE['projection_hidden']).cuda()
                            projection.load_state_dict(state['projection'])
                            logits = proto_logits(projection(original), train_labels, projection(query), scale=10)
                        output.append((method, seed, logits.softmax(-1)[:, 1].cpu().numpy()))
                    if (arm, seed) in members:
                        output.append(('lora', seed, torch.cat(scores[arm, seed]).numpy()))
                for method, seed, probability in output:
                    np.save(OUT / 'scores' / f'{split}_{variant}_{arm}_{method}_{seed}.npy', probability)
                    record(arm, method, seed, split, variant, probability)
        save(marker, {'records': records[first:], 'failures': missing})
        del members
        torch.cuda.empty_cache()
    save(OUT / 'evaluation.json', {'records': records, 'size_only_baseline': size_baseline(),
                                   'segmentation_failures': failures, 'device': torch.cuda.get_device_name(0),
                                   'torch': torch.__version__,
                                   'peak_reserved_gib': torch.cuda.max_memory_reserved()/1024**3})


def nested_supports(rows, trials, largest, seed):
    """Extend canonical episodes: each K up to 20 is identical to data/episodes."""
    pools = [[r for r in rows if int(r['label']) == label] for label in [0, 1]]
    index = {r['sample_id']: i for i, r in enumerate(rows)}
    supports = []
    for trial in range(trials):
        rng = random.Random(seed + trial)
        supports.append([[index[s] for s in sample_patient_balanced(pool, largest, rng)] for pool in pools])
    return np.array(supports)


def curve():
    c = CONFIG['curve']
    rows = split_rows('train')
    supports = nested_supports(rows, c['trials'], max(c['shots']), c['seed'])
    for line in (ROOT / 'data/episodes/classification.jsonl').read_text(encoding='utf-8').splitlines():
        episode = json.loads(line)
        ix = supports[episode['trial'], :, :episode['shots_per_class']].reshape(-1)
        if [rows[i]['sample_id'] for i in ix] != episode['support_ids']:
            raise ValueError('Extended supports differ from canonical episodes')
    train_labels = torch.tensor(labels_of('train'), device='cuda')
    records = []
    for arm, spec in CONFIG['arms'].items():
        bank, _ = cosine_centres(arm, train_labels)
        queries = [('val', spec['family'], np.load(OUT / 'cache' / spec['family'] / 'val_features.npy')[:, 0]),
                   ('test', spec['family'], np.load(OUT / 'features' / f'test_{spec["family"]}.npy'))]
        queries += [('aml', v, np.load(OUT / 'features' / f'aml_{v}.npy')) for v in spec['aml']]
        queries = [(s, v, torch.from_numpy(x).cuda(), torch.tensor(labels_of(s) == 1, device='cuda')) for s, v, x in queries]
        for k in c['shots']:
            found = {}
            for start in range(0, c['trials'], 50):
                index = torch.tensor(supports[start:start+50, :, :k], device='cuda').long()
                support = bank[index]
                centres = support.mean(2)
                centres = centres / centres.norm(dim=-1, keepdim=True)
                head = nn.Parameter(centres.clone())
                optimizer = torch.optim.Adam([head], lr=c['head_lr'])
                examples = support.flatten(1, 2)
                target = torch.tensor([0]*k + [1]*k, device='cuda').repeat(len(index))
                for _ in range(c['head_steps']):
                    optimizer.zero_grad()
                    logits = c['logit_scale'] * examples @ F.normalize(head, dim=-1).transpose(1, 2)
                    # Summed over trials, so each trial sees exactly its own mean-loss gradient.
                    (F.cross_entropy(logits.flatten(0, 1), target, reduction='sum')/(2*k)).backward()
                    optimizer.step()
                with torch.no_grad():
                    for method, weight in [('cosine', centres), ('head_only', F.normalize(head, dim=-1))]:
                        for split, variant, query, truth in queries:
                            logits = query @ weight.transpose(1, 2)
                            predicted = logits[..., 1] >= logits[..., 0]
                            tp = (predicted & truth).sum(1).float()
                            tn = (~predicted & ~truth).sum(1).float()
                            error = (predicted != truth).sum(1).float()
                            values = torch.stack([.5*(2*tp/(2*tp+error) + 2*tn/(2*tn+error)), tp/truth.sum(), tn/(~truth).sum()], 1)
                            found.setdefault((method, split, variant), []).append(values.cpu().numpy())
            for (method, split, variant), values in found.items():
                values = np.concatenate(values)
                records.append({'arm': arm, 'method': method, 'split': split, 'variant': variant, 'shots_per_class': k,
                                'trials': len(values),
                                **{name: {'mean': float(values[:, i].mean()), 'sd': float(values[:, i].std(ddof=1))}
                                   for i, name in enumerate(['macro_f1', 'sensitivity', 'specificity'])}})
        print('label-budget curve:', arm, flush=True)
    save(OUT / 'curve.json', {'records': records, 'canonical_prefix_verified': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, parents=[options])
    parser.add_argument('--stage', choices=['train', 'evaluate', 'curve', 'all'], default='all')
    arguments = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('A local CUDA GPU is required')
    torch.cuda.set_per_process_memory_fraction(CONFIG['max_vram_fraction'], 0)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, function in [('train', train), ('evaluate', evaluate), ('curve', curve)]:
        if arguments.stage in [name, 'all']:
            began = time.monotonic()
            function()
            print(f'== {name} finished in {(time.monotonic()-began)/60:.1f} min', flush=True)
