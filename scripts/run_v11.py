"""Protocol v1.1 on the local GPU: rotation-aware LoRA CV ensemble and a first look at the
C-NMC preliminary test. Stages (resumable, in order):

  prepare   unlabeled manifest of the preliminary test, patient and pixel leakage checks
  cache     8-view prefix tokens and multi-layer features for C-NMC train+val
  cv        5 patient-grouped folds: LoRA (early stopping on an inner patient split), SVM
  select    out-of-fold ensemble, Platt calibration, threshold, then hash lock
  final     read preliminary-test labels once; also C-NMC test and AML follow-up
  adapt     AML few-label adaptation, 300 trials
"""
import argparse
import csv
import ctypes
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from bloodcells.data import read_manifest, classification_tensor
from bloodcells.segment import isolate_cell
from bloodcells.stain import normalize_reinhard
from scripts.evaluate_predictions import metrics
from scripts.report_final23 import patient_bootstrap
from scripts.run_full_classification import install_lora, encode_tokens, class_centers

CONFIG = json.loads((ROOT / 'configs/v11_protocol.json').read_text(encoding='utf-8'))
RECIPE = json.loads((ROOT / CONFIG['training']).read_text(encoding='utf-8'))
OUT = ROOT / CONFIG['output']
PRELIM = ROOT / 'data/raw/cnmc/C-NMC_Leukemia/validation_data'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PowerStatus(ctypes.Structure):
    _fields_ = [('ac', ctypes.c_byte), ('flag', ctypes.c_byte), ('percent', ctypes.c_ubyte),
                ('saver', ctypes.c_byte), ('life', ctypes.c_ulong), ('full', ctypes.c_ulong)]


def check_battery():
    status = PowerStatus()
    if sys.platform == 'win32' and ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) \
            and status.ac == 0 and status.percent <= 30:
        raise SystemExit(f'On battery at {status.percent}%: stopped. Plug in and rerun the same command.')


# ---------------------------------------------------------------- data

def rows_of(name):
    if name == 'trainval':
        return read_manifest('data/splits/cnmc_train.csv') + read_manifest('data/splits/cnmc_val.csv')
    if name == 'cnmc_prelim':
        return load(OUT / 'prelim_manifest.json')
    return read_manifest({'cnmc_test': 'data/splits/cnmc_test.csv', 'aml': 'data/splits/aml_external_test.csv'}[name])


def labels_of(name):
    if name == 'cnmc_prelim':
        # The only place the preliminary-test labels are read.
        if not (OUT / 'final.lock.json').exists():
            raise RuntimeError('Preliminary-test labels are sealed until the v1.1 lock exists')
        with (PRELIM / 'C-NMC_test_prelim_phase_data_labels.csv').open(encoding='utf-8') as stream:
            truth = {r['new_names']: int(r['labels']) for r in csv.DictReader(stream)}
        return np.array([truth[Path(r['path']).name] for r in rows_of(name)])
    return np.array([int(r['label']) for r in rows_of(name)])


def prepare():
    """Unlabeled manifest: Patient_ID holds the original file name, used only for the subject."""
    path = OUT / 'prelim_manifest.json'
    if path.exists():
        return
    with (PRELIM / 'C-NMC_test_prelim_phase_data_labels.csv').open(encoding='utf-8') as stream:
        subjects = {r['new_names']: r['Patient_ID'].split('_')[1] for r in csv.DictReader(stream)}
    rows = []
    for name in sorted(subjects, key=lambda n: int(n.split('.')[0])):
        subject = subjects[name]
        rows.append({'sample_id': 'cnmc_prelim:' + name, 'path': f'data/raw/cnmc/C-NMC_Leukemia/validation_data/C-NMC_test_prelim_phase_data/{name}',
                     'patient_id': 'cnmc_prelim:' + subject.lower(), 'sha256': digest(ROOT / f'data/raw/cnmc/C-NMC_Leukemia/validation_data/C-NMC_test_prelim_phase_data/{name}')})
    known = set()
    for split in ['train', 'val', 'test']:
        for r in read_manifest(f'data/splits/cnmc_{split}.csv'):
            known.add(r['patient_id'].split(':')[-1].lower())
    overlap = {r['patient_id'].split(':')[-1] for r in rows} & known

    def pixel(row):
        with Image.open(ROOT / row['path']) as image:
            rgb = image.convert('RGB')
            return hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode() + rgb.tobytes()).hexdigest()

    with ThreadPoolExecutor(CONFIG['threads']) as pool:
        pixels = list(pool.map(pixel, rows))
    with (ROOT / 'data/manifests/classification.csv').open(encoding='utf-8') as stream:
        seen = {r['pixel_sha256'] for r in csv.DictReader(stream)}
    if len(rows) != 1867 or overlap or len(pixels) != len(set(pixels)):
        raise ValueError(f'Unexpected preliminary test: rows={len(rows)} overlap={overlap}')
    # A subject sharing any exact image with our data may be a relabelled known patient: drop it whole.
    copied = {r['sample_id']: r['patient_id'] for r, p in zip(rows, pixels) if p in seen}
    excluded = set(copied.values())
    kept = [r for r in rows if r['patient_id'] not in excluded]
    save(OUT / 'prelim_integrity.json', {
        'images_released': len(rows), 'images_kept': len(kept), 'subjects_kept': len({r['patient_id'] for r in kept}),
        'subject_id_overlap_with_train_val_test': 0, 'exact_copies_of_development_images': copied,
        'excluded_subjects': sorted(excluded), 'labels_read': False,
        'rule': 'Exclude every preliminary-test subject that shares an exact pixel copy with any manifest image.'})
    save(path, kept)


# ---------------------------------------------------------------- encoding

def d8(x, k):
    x = torch.rot90(x, k % 4, (-2, -1))
    return x.flip(-1) if k >= 4 else x


def backbone():
    from transformers import AutoModel, AutoImageProcessor
    kwargs = {'revision': CONFIG['revision'], 'local_files_only': True}
    processor = AutoImageProcessor.from_pretrained(CONFIG['model'], **kwargs)
    model = AutoModel.from_pretrained(CONFIG['model'], attn_implementation='sdpa', **kwargs)
    return processor, model.cuda().eval().requires_grad_(False)


def lora_member(model, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    blocks, norm = install_lora(model, RECIPE)
    if {n for n, p in blocks.named_parameters() if p.requires_grad} != set(state['adapters']):
        raise ValueError('Incomplete adapter checkpoint')
    with torch.no_grad():
        for name, parameter in blocks.named_parameters():
            if name in state['adapters']:
                parameter.copy_(state['adapters'][name])
    head = nn.Linear(384, 2).cuda()
    head.load_state_dict(state['head'])
    return blocks.eval().requires_grad_(False), norm, head.eval().requires_grad_(False)


def encode(name, processor, model, members=None, tokens_path=None):
    """Features averaged over 8 views, size descriptors, optional fp16 prefix tokens, LoRA scores."""
    reference = load(OUT / 'reference.json')
    rows = rows_of(name)
    members = members or {}

    def prepare_one(row):
        with Image.open(ROOT / row['path']) as image:
            image = image.convert('RGB')
        found = True
        if name == 'aml':
            image, found = isolate_cell(image)
        image = normalize_reinhard(image, reference)
        mask = np.asarray(image).max(-1) > 15
        ys, xs = np.nonzero(mask)
        size = [mask.mean(), mask.mean()**.5, np.ptp(ys) if len(ys) else 0, np.ptp(xs) if len(xs) else 0]
        grid = Image.fromarray(mask.astype('uint8')*255).resize((224, 224))
        weight = F.avg_pool2d(torch.from_numpy(np.asarray(grid) / 255.).float()[None, None], 14)[0, 0]
        return classification_tensor(image, mean=processor.image_mean, std=processor.image_std), weight, size, found

    count = len(rows)
    features = np.zeros((count, 5, 384), 'float32')
    sizes = np.zeros((count, 4), 'float32')
    scores = {key: np.zeros((count, 8), 'float32') for key in members}
    tokens = None
    if tokens_path is not None:
        tokens = np.lib.format.open_memmap(tokens_path, mode='w+', dtype='float16', shape=(count, 8, 257, 384))
    captured = {}
    hook = model.encoder.layer[-RECIPE['lora_blocks']].register_forward_pre_hook(
        lambda module, args: captured.update(prefix=args[0].detach()))
    missing = 0
    size = CONFIG['image_batch']
    began = time.monotonic()
    with ThreadPoolExecutor(CONFIG['threads']) as pool, torch.inference_mode():
        for offset in range(0, count, size):
            check_battery()
            batch = list(pool.map(prepare_one, rows[offset:offset+size]))
            n = len(batch)
            x = torch.stack([b[0] for b in batch]).cuda()
            weight = torch.stack([b[1] for b in batch]).cuda()
            sizes[offset:offset+n] = [b[2] for b in batch]
            missing += sum(not b[3] for b in batch)
            views = torch.cat([d8(x, k) for k in range(8)])  # view-major: [k*n + i]
            masks = torch.cat([d8(weight, k) for k in range(8)]).flatten(1)
            output = model(pixel_values=views, output_hidden_states=True)
            last = output.last_hidden_state
            foreground = (last[:, 1:] * masks[..., None]).sum(1) / masks.sum(1, keepdim=True).clamp_min(1e-4)
            hidden = [model.layernorm(h)[:, 0] for h in output.hidden_states[-4:-1]]
            stacked = torch.stack([F.normalize(v.float(), dim=-1) for v in [last[:, 0], foreground, *hidden]], 1)
            features[offset:offset+n] = stacked.reshape(8, n, 5, 384).mean(0).cpu().numpy()
            prefix = captured['prefix']
            if tokens is not None:
                tokens[offset:offset+n] = prefix.reshape(8, n, 257, 384).transpose(0, 1).half().cpu().numpy()
            for key, (blocks, norm, head) in members.items():
                probability = head(encode_tokens(blocks, norm, prefix)).softmax(-1)[:, 1]
                scores[key][offset:offset+n] = probability.reshape(8, n).T.cpu().numpy()
            if offset // size % 25 == 0:
                print(f'encode {name}: {offset+n}/{count} {time.monotonic()-began:.0f}s', flush=True)
    hook.remove()
    if tokens is not None:
        tokens.flush()
    return features, sizes, scores, missing


def cache():
    if (OUT / 'trainval.json').exists():
        return
    source = ROOT / CONFIG['stain_reference']
    reference = load(source)
    published = load(ROOT / 'output/reports/stain_ablation.json')['reference']
    if max(abs(a-b) for k in ['mean_lab', 'std_lab'] for a, b in zip(reference[k], published[k])) > 1e-3:
        raise ValueError('Stain reference differs from the published one')
    save(OUT / 'reference.json', reference)
    processor, model = backbone()
    features, sizes, _, _ = encode('trainval', processor, model, tokens_path=OUT / 'trainval_tokens.npy')
    np.save(OUT / 'trainval_features.npy', features)
    np.save(OUT / 'trainval_sizes.npy', sizes)
    save(OUT / 'trainval.json', {'images': len(features), 'views': 8, 'token_dtype': 'float16'})


# ---------------------------------------------------------------- cross-validation

def folds():
    from sklearn.model_selection import StratifiedGroupKFold
    rows = rows_of('trainval')
    y = labels_of('trainval')
    groups = np.array([r['patient_id'] for r in rows])
    outer = list(StratifiedGroupKFold(CONFIG['folds'], shuffle=True, random_state=CONFIG['seed']).split(y, y, groups))
    result = []
    for number, (fit, held) in enumerate(outer):
        inner = StratifiedGroupKFold(CONFIG['inner_folds'], shuffle=True, random_state=CONFIG['seed']+number)
        train, stop = next(inner.split(fit, y[fit], groups[fit]))
        result.append({'train': fit[train], 'stop': fit[stop], 'held': held})
        assert not set(groups[fit[train]]) & set(groups[fit[stop]]) and not set(groups[fit]) & set(groups[held])
    return result


def train_fold(number, split, model):
    output = OUT / 'cv' / f'fold{number}'
    if (output / 'training.json').exists():
        return
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(CONFIG['seed'] + number)
    tokens = np.load(OUT / 'trainval_tokens.npy', mmap_mode='r')
    cls = torch.from_numpy(np.load(OUT / 'trainval_features.npy')[:, 0]).cuda()
    y = torch.tensor(labels_of('trainval'), device='cuda')
    train, stop, held = split['train'], split['stop'], split['held']

    def read(index, views):
        order = np.argsort(index)  # sorted reads are much faster on a memmap
        data = np.empty((len(index), 257, 384), 'float16')
        data[order] = tokens[index[order], views[order]]
        return torch.from_numpy(data).cuda().float()

    head = nn.Linear(384, 2).cuda()
    with torch.no_grad():
        head.weight.copy_(10 * class_centers(cls[train], y[train]))
        head.bias.zero_()
    blocks, norm = install_lora(model, RECIPE)
    groups = [{'params': [p for p in blocks.parameters() if p.requires_grad], 'lr': RECIPE['lora_lr']},
              {'params': head.parameters(), 'lr': RECIPE['head_lr']}]
    optimizer = torch.optim.AdamW(groups, weight_decay=RECIPE['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=RECIPE['epochs'], eta_min=1e-6)
    parameters = [p for g in groups for p in g['params']]
    weights = len(train) / (2 * torch.bincount(y[train]).float())
    best, best_epoch, history = -1., 0, []
    began = time.monotonic()
    generator = np.random.default_rng(CONFIG['seed'] + number)

    def predict(index, views):
        values = []
        for start in range(0, len(index), RECIPE['query_batch_size']):
            part = index[start:start+RECIPE['query_batch_size']]
            values.append(head(encode_tokens(blocks, norm, read(part, np.full(len(part), views)))).softmax(-1)[:, 1])
        return torch.cat(values).cpu().numpy()

    for epoch in range(1, RECIPE['epochs'] + 1):
        check_battery()
        blocks.train()
        head.train()
        order = generator.permutation(train)
        total = 0.
        for start in range(0, len(order), RECIPE['token_batch_size']):
            index = order[start:start+RECIPE['token_batch_size']]
            views = generator.integers(0, 8, len(index))
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(encode_tokens(blocks, norm, read(index, views))), y[index], weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 3.)
            optimizer.step()
            total += float(loss.detach()) * len(index)
        blocks.eval()
        head.eval()
        with torch.inference_mode():
            result = metrics(y[stop].cpu().numpy(), predict(stop, 0))
        history.append({'epoch': epoch, 'loss': total/len(train), **result})
        if result['macro_f1'] > best:
            best, best_epoch = result['macro_f1'], epoch
            torch.save({'head': head.state_dict(), 'epoch': epoch,
                        'adapters': {n: p.detach().cpu().clone() for n, p in blocks.named_parameters() if p.requires_grad}},
                       output / 'best.partial.pt')
            (output / 'best.partial.pt').replace(output / 'best.pt')
        scheduler.step()
        print(f'fold {number} epoch {epoch}: inner-stop F1={result["macro_f1"]:.4f} best={best:.4f}@{best_epoch} '
              f'{time.monotonic()-began:.0f}s', flush=True)
        if epoch - best_epoch >= RECIPE['patience']:
            break
    blocks, norm, head = lora_member(model, output / 'best.pt')
    with torch.inference_mode():
        held_scores = np.stack([predict(held, k) for k in range(8)], 1)
    np.save(output / 'held_scores.npy', held_scores)
    save(output / 'training.json', {'best_epoch': best_epoch, 'epochs': epoch, 'inner_stop_macro_f1': best,
                                    'train_images': len(train), 'stop_images': len(stop), 'held_images': len(held),
                                    'seconds': time.monotonic()-began, 'sha256': digest(output / 'best.pt'),
                                    'history': history})


def svm():
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return make_pipeline(StandardScaler(), PCA(CONFIG['svm']['pca'], random_state=CONFIG['seed']),
                         SVC(C=CONFIG['svm']['C'], class_weight='balanced'))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def cv():
    _, model = backbone()
    features = np.load(OUT / 'trainval_features.npy').reshape(-1, 5*384)
    y = labels_of('trainval')
    for number, split in enumerate(folds()):
        train_fold(number, split, model)
        path = OUT / 'cv' / f'fold{number}' / 'svm.pkl'
        if not path.exists():
            fitted = svm().fit(features[np.concatenate([split['train'], split['stop']])], y[np.concatenate([split['train'], split['stop']])])
            path.write_bytes(pickle.dumps(fitted))
            np.save(path.with_name('held_svm.npy'), sigmoid(fitted.decision_function(features[split['held']])))
        torch.cuda.empty_cache()
    (OUT / 'trainval_tokens.npy').unlink(missing_ok=True)  # 11 GB, rebuilt by the cache stage if needed


# ---------------------------------------------------------------- selection and lock

def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p / (1-p))


def ensemble(lora_tta, svm_probability, calibration):
    raw = (lora_tta + svm_probability) / 2
    return sigmoid(calibration[0] * logit(raw) + calibration[1])


def macro_f1(y, p, threshold):
    predicted = p >= threshold
    tp, tn = (predicted & (y == 1)).sum(), (~predicted & (y == 0)).sum()
    error = (predicted != (y == 1)).sum()
    return .5 * (2*tp/(2*tp+error) + 2*tn/(2*tn+error))


def evaluate(y, p, threshold, rows=None):
    decisions = (p >= threshold).astype(float)
    result = metrics(y, decisions)  # counts at the chosen threshold
    result.update({k: v for k, v in metrics(y, p).items() if k in ['auroc', 'auprc']})  # threshold-free
    if rows is not None and all(r['patient_id'] for r in rows):
        result['patient_ci95'] = patient_bootstrap(rows, y, (p >= threshold).astype(float))
    return result


def select():
    from sklearn.linear_model import LogisticRegression
    y = labels_of('trainval')
    rows = rows_of('trainval')
    oof = {name: np.zeros(len(y)) for name in ['lora_view0', 'lora_tta', 'svm']}
    for number, split in enumerate(folds()):
        held = np.load(OUT / 'cv' / f'fold{number}' / 'held_scores.npy')
        oof['lora_view0'][split['held']] = held[:, 0]
        oof['lora_tta'][split['held']] = held.mean(1)
        oof['svm'][split['held']] = np.load(OUT / 'cv' / f'fold{number}' / 'held_svm.npy')
    platt = LogisticRegression(C=1e6).fit(logit((oof['lora_tta'] + oof['svm'])/2)[:, None], y)
    calibration = [float(platt.coef_[0, 0]), float(platt.intercept_[0])]
    calibrated = ensemble(oof['lora_tta'], oof['svm'], calibration)
    start, end, step = CONFIG['threshold_grid']
    grid = np.round(np.arange(start, end + step/2, step), 4)
    threshold = float(max(grid, key=lambda t: (macro_f1(y, calibrated, t), -abs(t-.5))))
    sizes = np.load(OUT / 'trainval_sizes.npy')
    report = {name: evaluate(y, p, .5, rows) for name, p in oof.items()}
    report['ensemble_calibrated_at_0.5'] = evaluate(y, calibrated, .5, rows)
    report['ensemble_calibrated_at_threshold'] = evaluate(y, calibrated, threshold, rows)
    from sklearn.model_selection import cross_val_predict, StratifiedGroupKFold
    size_model = size_baseline()
    size_oof = cross_val_predict(size_model, sizes, y, groups=[r['patient_id'] for r in rows], method='predict_proba',
                                 cv=StratifiedGroupKFold(CONFIG['folds'], shuffle=True, random_state=CONFIG['seed']))[:, 1]
    report['size_only'] = evaluate(y, size_oof, .5, rows)
    selection = {'calibration': calibration, 'threshold': threshold, 'out_of_fold': report,
                 'folds': [{k: int(len(v)) for k, v in f.items()} for f in folds()],
                 'epochs': [load(OUT / 'cv' / f'fold{n}' / 'training.json')['best_epoch'] for n in range(CONFIG['folds'])]}
    save(OUT / 'selection.json', selection)
    sources = ['configs/v11_protocol.json', CONFIG['training'], 'scripts/run_v11.py', 'bloodcells/segment.py',
               'bloodcells/stain.py', 'bloodcells/data.py', 'bloodcells/adaptation.py', 'runs/v11/reference.json',
               'runs/v11/selection.json', 'runs/v11/prelim_manifest.json']
    sources += [f'runs/v11/cv/fold{n}/{f}' for n in range(CONFIG['folds']) for f in ['best.pt', 'svm.pkl']]
    lock = {p: digest(ROOT / p) for p in sources}
    path = OUT / 'final.lock.json'
    if path.exists() and load(path) != lock:
        raise ValueError('Locked v1.1 artifacts changed')
    save(path, lock)
    for name, value in report.items():
        print(f'OOF {name:34} F1={100*value["macro_f1"]:.2f} se={100*value["sensitivity"]:.2f} '
              f'sp={100*value["specificity"]:.2f} auc={100*value["auroc"]:.2f}', flush=True)
    print('threshold', threshold, 'calibration', calibration)


def size_baseline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000))


# ---------------------------------------------------------------- final evaluation

def final():
    lock = load(OUT / 'final.lock.json')
    changed = [p for p, h in lock.items() if digest(ROOT / p) != h]
    if changed:
        raise ValueError(f'Locked artifacts changed: {changed}')
    if (OUT / 'final.json').exists():
        return
    selection = load(OUT / 'selection.json')
    processor, model = backbone()
    members = {f'fold{n}': lora_member(model, OUT / 'cv' / f'fold{n}' / 'best.pt') for n in range(CONFIG['folds'])}
    members['previous_lora'] = lora_member(model, ROOT / 'runs/local_crosssource/models/reinhard_aug/20261115/lora/best.pt')
    svms = [pickle.loads((OUT / 'cv' / f'fold{n}' / 'svm.pkl').read_bytes()) for n in range(CONFIG['folds'])]
    train_sizes = np.load(OUT / 'trainval_sizes.npy')
    size_model = size_baseline().fit(train_sizes, labels_of('trainval'))
    results = {}
    for name in ['cnmc_prelim', 'cnmc_test', 'aml']:
        features, sizes, scores, missing = encode(name, processor, model, members)
        np.save(OUT / f'{name}_features.npy', features)
        svm_probability = np.mean([sigmoid(m.decision_function(features.reshape(-1, 5*384))) for m in svms], 0)
        lora_tta = np.mean([scores[f'fold{n}'].mean(1) for n in range(CONFIG['folds'])], 0)
        combined = ensemble(lora_tta, svm_probability, selection['calibration'])
        candidates = {
            'previous_lora (week 1, no TTA)': (scores['previous_lora'][:, 0], .5),
            'previous_lora + D8 TTA': (scores['previous_lora'].mean(1), .5),
            'cv_lora_ensemble + D8 TTA': (lora_tta, .5),
            'multi-layer D8 SVM': (svm_probability, .5),
            'v1.1 ensemble, threshold 0.5': (combined, .5),
            'v1.1 ensemble, selected threshold (primary)': (combined, selection['threshold']),
            'size only': (size_model.predict_proba(sizes)[:, 1], .5),
        }
        y = labels_of(name)
        rows = rows_of(name)
        np.savez(OUT / f'{name}_scores.npz', labels=y, ensemble=combined, lora_tta=lora_tta, svm=svm_probability,
                 previous=scores['previous_lora'])
        results[name] = {'images': len(y), 'segmentation_failures': missing,
                         'results': {k: evaluate(y, p, t, rows) for k, (p, t) in candidates.items()}}
        for key, value in results[name]['results'].items():
            ci = value.get('patient_ci95')
            ci = f' CI95 {100*ci["low95"]:.1f}-{100*ci["high95"]:.1f}' if ci else ''
            print(f'{name:12} {key:46} F1={100*value["macro_f1"]:.2f} se={100*value["sensitivity"]:.2f} '
                  f'sp={100*value["specificity"]:.2f} auc={100*value["auroc"]:.2f}{ci}', flush=True)
        save(OUT / 'final.partial.json', results)
    save(OUT / 'final.json', {'threshold': selection['threshold'], 'calibration': selection['calibration'],
                              'results': results, 'device': torch.cuda.get_device_name(0)})


# ---------------------------------------------------------------- AML few-label adaptation

def adapt():
    """Hyperparameters fixed in the config before this stage first ran."""
    c = CONFIG['adaptation']
    data = np.load(OUT / 'aml_scores.npz')
    y = data['labels']
    target = np.load(OUT / 'aml_features.npy')[:, :2].reshape(len(y), -1)
    source = np.load(OUT / 'trainval_features.npy')[:, :2].reshape(-1, 768)
    source_y = labels_of('trainval')
    mean, std = source.mean(0), source.std(0) + 1e-6
    device = 'cuda'
    X = torch.tensor((target - mean) / std, device=device, dtype=torch.float32)
    S = torch.tensor((source - mean) / std, device=device, dtype=torch.float32)
    ys = torch.tensor(source_y, device=device, dtype=torch.float32)
    yt = torch.tensor(y, device=device)
    rng = np.random.default_rng(CONFIG['seed'])
    query = np.zeros(len(y), bool)
    for label in [0, 1]:
        index = np.flatnonzero(y == label)
        query[rng.choice(index, int(round(len(index) * c['query_fraction'])), replace=False)] = True
    pool = [np.flatnonzero(~query & (y == label)) for label in [0, 1]]
    q = torch.tensor(np.flatnonzero(query), device=device)

    # Source logistic regression on the same features, the starting point for L2-SP.
    w0 = torch.zeros(768, device=device, requires_grad=True)
    b0 = torch.zeros(1, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w0, b0], lr=c['lr'])
    balance = torch.where(ys == 1, .5 / ys.mean(), .5 / (1 - ys.mean()))
    for _ in range(c['lr_steps']):
        optimizer.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(S @ w0 + b0, ys, reduction='none') * balance).mean() \
            + c['weight_decay'] * w0.square().sum()
        loss.backward()
        optimizer.step()
    w0, b0 = w0.detach(), b0.detach()

    def summary(predicted):
        truth = yt[q].bool()
        tp = (predicted & truth).sum(1).float()
        tn = (~predicted & ~truth).sum(1).float()
        error = (predicted != truth).sum(1).float()
        values = torch.stack([.5*(2*tp/(2*tp+error) + 2*tn/(2*tn+error)), tp/truth.sum(), tn/(~truth).sum()], 1).cpu().numpy()
        return {name: {'mean': float(values[:, i].mean()), 'sd': float(values[:, i].std(ddof=1))}
                for i, name in enumerate(['macro_f1', 'sensitivity', 'specificity'])}

    source_ensemble = torch.tensor(data['ensemble'], device=device)
    threshold = load(OUT / 'selection.json')['threshold']
    records = [{'method': 'source v1.1 ensemble (no target labels)', 'shots_per_class': 0,
                **summary((source_ensemble[q] >= threshold)[None])},
               {'method': 'source logistic regression (no target labels)', 'shots_per_class': 0,
                **summary(((X[q] @ w0 + b0) >= 0)[None])}]
    for k in c['shots']:
        support = np.stack([np.concatenate([rng.choice(pool[label], k, replace=False) for label in [0, 1]])
                            for _ in range(c['trials'])])
        s = torch.tensor(support, device=device)
        target_y = torch.tensor([0]*k + [1]*k, device=device, dtype=torch.float32).expand(len(s), -1)
        # Threshold re-chosen on the 2k labelled target cells, model unchanged.
        grid = torch.linspace(.05, .95, 91, device=device)
        support_scores = source_ensemble[s]
        best = []
        for row, truth in zip(support_scores, target_y.bool()):
            predicted = row[None] >= grid[:, None]
            tp, tn = (predicted & truth).sum(1).float(), (~predicted & ~truth).sum(1).float()
            error = (predicted != truth).sum(1).float()
            f1 = .5*(2*tp/(2*tp+error).clamp_min(1) + 2*tn/(2*tn+error).clamp_min(1)) - 1e-3*(grid-threshold).abs()
            best.append(grid[f1.argmax()])
        records.append({'method': 'source ensemble + threshold from target support', 'shots_per_class': k,
                        **summary(source_ensemble[q][None] >= torch.stack(best)[:, None])})
        # Target-only cosine prototype.
        feats = F.normalize(X[s], dim=-1)
        centres = F.normalize(torch.stack([feats[:, :k].mean(1), feats[:, k:].mean(1)], 1), dim=-1)
        logits = F.normalize(X[q], dim=-1) @ centres.transpose(1, 2)
        records.append({'method': 'target-only prototype', 'shots_per_class': k, **summary(logits[..., 1] >= logits[..., 0])})
        # Target-only and source-initialised (L2-SP) logistic regression, batched over trials.
        for method, start, penalty in [('target-only logistic regression', None, 0.), ('source + target, L2-SP', w0, c['l2sp'])]:
            w = (start.expand(len(s), -1).clone() if start is not None else torch.zeros(len(s), 768, device=device)).requires_grad_(True)
            b = (b0.expand(len(s), -1).clone() if start is not None else torch.zeros(len(s), 1, device=device)).requires_grad_(True)
            optimizer = torch.optim.Adam([w, b], lr=c['lr'])
            for _ in range(c['lr_steps']):
                optimizer.zero_grad()
                logits = torch.einsum('tnd,td->tn', X[s], w) + b
                anchor = (w - start).square().sum(1) * penalty if start is not None else 0.
                loss = F.binary_cross_entropy_with_logits(logits, target_y, reduction='none').mean(1) \
                    + c['weight_decay'] * w.square().sum(1) * (start is None) + anchor
                loss.sum().backward()
                optimizer.step()
            with torch.no_grad():
                records.append({'method': method, 'shots_per_class': k, **summary((X[q] @ w.T + b.T).T >= 0)})
        print('adaptation', k, flush=True)
    save(OUT / 'adaptation.json', {'query_images': int(query.sum()), 'records': records,
                                   'limitation': 'AML has no patient IDs; support and query may share patients.'})
    for r in records:
        print(f'{r["shots_per_class"]:3} {r["method"]:48} F1={100*r["macro_f1"]["mean"]:.2f}±{100*r["macro_f1"]["sd"]:.2f} '
              f'se={100*r["sensitivity"]["mean"]:.1f} sp={100*r["specificity"]["mean"]:.1f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare', 'cache', 'cv', 'select', 'final', 'adapt', 'all'], default='all')
    stage = parser.parse_args().stage
    if not torch.cuda.is_available():
        raise SystemExit('A local CUDA GPU is required')
    OUT.mkdir(parents=True, exist_ok=True)
    for name, function in [('prepare', prepare), ('cache', cache), ('cv', cv), ('select', select),
                           ('final', final), ('adapt', adapt)]:
        if stage in [name, 'all']:
            began = time.monotonic()
            function()
            print(f'== {name} finished in {(time.monotonic()-began)/60:.1f} min', flush=True)
