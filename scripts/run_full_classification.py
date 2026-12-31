"""Full-label classification with train-fit Reinhard and color augmentation."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from bloodcells.adaptation import LoRALinear, EpisodicProjection, proto_logits
from bloodcells.data import read_manifest, classification_tensor
from bloodcells.stain import normalize_reinhard, color_views
from scripts.run_smoke import save_json, gpu_budget, gpu_stats
from scripts.evaluate_predictions import metrics


def configuration():
    return json.loads((ROOT / 'configs/full_classification.json').read_text())


def output_directory():
    return ROOT / configuration()['output']


class ColorDataset(Dataset):
    def __init__(self, split, reference, config, processor):
        self.rows = read_manifest(f'data/splits/cnmc_{split}.csv')
        self.split = split
        self.reference = reference
        self.config = config
        self.mean = processor.image_mean
        self.std = processor.image_std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        row = self.rows[index]
        with Image.open(ROOT / row['path']) as image:
            image = normalize_reinhard(image.convert('RGB'), self.reference)
        images = [image]
        if self.split == 'train':
            images = color_views(image, row['sample_id'], self.config['seed'], self.config['train_views'])
        pixels = torch.stack([classification_tensor(image, mean=self.mean, std=self.std) for image in images])
        return pixels


def load_backbone(config):
    from transformers import AutoModel, AutoImageProcessor
    kwargs = {'revision': config['revision'], 'local_files_only': True}
    processor = AutoImageProcessor.from_pretrained(config['model'], **kwargs)
    model = AutoModel.from_pretrained(config['model'], attn_implementation='sdpa', **kwargs).cuda().eval()
    return processor, model


def create_cache(splits):
    config = configuration()
    output = output_directory()
    cache = output / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    reference = json.loads((ROOT / config['reference']).read_text())
    assert reference['fit_split'] == 'cnmc_train' and not reference['labels_used']
    processor, model = load_backbone(config)
    capture = {}

    def capture_input(module, args):
        capture['tokens'] = args[0].detach()

    handle = model.encoder.layer[-config['lora_blocks']].register_forward_pre_hook(capture_input)
    for split in splits:
        marker = cache / f'{split}.json'
        if marker.exists():
            continue
        dataset = ColorDataset(split, reference, config, processor)
        views = config['train_views'] if split == 'train' else 1
        loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=config['workers'])
        feature_array = None
        token_array = None
        offset = 0
        parity = 0.0
        with torch.inference_mode():
            for pixels in loader:
                batch = len(pixels)
                values = model(pixel_values=pixels.flatten(0, 1).cuda()).last_hidden_state[:, 0].float()
                features = F.normalize(values, dim=-1)
                tokens = capture['tokens']
                if offset == 0:
                    reconstructed = tokens
                    for block in model.encoder.layer[-config['lora_blocks']:]:
                        reconstructed = block(reconstructed)
                    reconstructed = F.normalize(model.layernorm(reconstructed)[:, 0].float(), dim=-1)
                    parity = float((features - reconstructed).abs().max())
                    if parity > 1e-5:
                        raise ValueError('Last-block cache reconstruction failed')
                    feature_array = np.lib.format.open_memmap(cache / f'{split}_features.npy', mode='w+', dtype='float32', shape=(len(dataset), views, 384))
                    token_array = np.lib.format.open_memmap(cache / f'{split}_tokens.npy', mode='w+', dtype='float32', shape=(len(dataset), views, *tokens.shape[1:]))
                feature_array[offset:offset + batch] = features.reshape(batch, views, -1).cpu().numpy()
                token_array[offset:offset + batch] = tokens.reshape(batch, views, *tokens.shape[1:]).cpu().numpy()
                offset += batch
                if offset % 1024 == 0:
                    print('Cache progress', split, offset, '/', len(dataset), flush=True)
        feature_array.flush()
        token_array.flush()
        save_json(marker, {'sample_ids': [r['sample_id'] for r in dataset.rows], 'labels': [int(r['label']) for r in dataset.rows], 'images': len(dataset), 'views': views, 'parity_max_abs': parity})
        print('Full-data cache completed', split, len(dataset), flush=True)
    handle.remove()
    save_json(output / ('test_cache_memory.json' if splits == ['test'] else 'cache_memory.json'), gpu_stats())


def load_arrays(split):
    cache = output_directory() / 'cache'
    metadata = json.loads((cache / f'{split}.json').read_text())
    rows = read_manifest(f'data/splits/cnmc_{split}.csv')
    if metadata['sample_ids'] != [r['sample_id'] for r in rows]:
        raise ValueError('Cached sample order mismatch')
    features = torch.from_numpy(np.load(cache / f'{split}_features.npy')).cuda()
    tokens = np.load(cache / f'{split}_tokens.npy', mmap_mode='r')
    labels = torch.tensor(metadata['labels'], device='cuda')
    return features, tokens, labels


def install_lora(model, config):
    blocks = nn.ModuleList(copy.deepcopy(list(model.encoder.layer[-config['lora_blocks']:]))).cuda()
    blocks.requires_grad_(False)
    for block in blocks:
        attention = block.attention
        attention.q_proj = LoRALinear(attention.q_proj, config['lora_rank'], config['lora_alpha'])
        attention.v_proj = LoRALinear(attention.v_proj, config['lora_rank'], config['lora_alpha'])
    norm = copy.deepcopy(model.layernorm).cuda().requires_grad_(False)
    return blocks, norm


def encode_tokens(blocks, norm, tokens):
    for block in blocks:
        tokens = block(tokens)
    return F.normalize(norm(tokens)[:, 0].float(), dim=-1)


def read_tokens(array, indices, views):
    data = np.array(array[indices, views], copy=True)
    return torch.from_numpy(data).cuda()


def class_centers(features, labels):
    return F.normalize(torch.stack([features[labels == label].mean(0) for label in [0, 1]]), dim=-1)


def train_branch(method):
    config = configuration()
    output = output_directory() / method
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config['seed'])
    train_features, train_tokens, train_labels = load_arrays('train')
    val_features, val_tokens, val_labels = load_arrays('val')
    train_original = train_features[:, 0]
    query = val_features[:, 0]
    centers = class_centers(train_original, train_labels)
    head = nn.Linear(384, 2).cuda()
    with torch.no_grad():
        head.weight.copy_(10 * centers)
        head.bias.zero_()
    projection = EpisodicProjection(hidden=config['projection_hidden']).cuda()
    blocks, norm = None, None
    if method == 'lora':
        _, model = load_backbone(config)
        model.requires_grad_(False)
        blocks, norm = install_lora(model, config)
        del model
        groups = [{'params': [p for p in blocks.parameters() if p.requires_grad], 'lr': config['lora_lr']}, {'params': head.parameters(), 'lr': config['head_lr']}]
    elif method == 'protonet':
        groups = [{'params': projection.parameters(), 'lr': config['projection_lr']}]
    else:
        groups = [{'params': head.parameters(), 'lr': config['head_lr']}]
    optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=1e-6)
    weights = len(train_labels) / (2 * torch.bincount(train_labels).float())
    best = -1.0
    best_epoch = 0
    history = []
    pool = [torch.where(train_labels == label)[0] for label in [0, 1]]
    batch_size = config['token_batch_size'] if method == 'lora' else config['batch_size']
    for epoch in range(1, config['epochs'] + 1):
        start = time.monotonic()
        permutation = torch.randperm(len(train_labels), device='cuda')
        seen = set()
        total_loss = 0.0
        head.train()
        projection.train()
        if blocks is not None:
            blocks.train()
        for offset in range(0, len(permutation), batch_size):
            indices = permutation[offset:offset + batch_size]
            seen.update(indices.cpu().tolist())
            views = torch.randint(config['train_views'], (len(indices),), device='cuda')
            features = train_features[indices, views]
            optimizer.zero_grad(set_to_none=True)
            if method == 'lora':
                tokens = read_tokens(train_tokens, indices.cpu().numpy(), views.cpu().numpy())
                logits = head(encode_tokens(blocks, norm, tokens))
            elif method == 'protonet':
                support_indices = []
                for label in [0, 1]:
                    available = pool[label][~torch.isin(pool[label], indices)]
                    chosen = available[torch.randperm(len(available), device='cuda')[:config['prototype_support_per_class']]]
                    support_indices.append(chosen)
                support_indices = torch.cat(support_indices)
                logits = proto_logits(projection(train_original[support_indices]), train_labels[support_indices], projection(features), scale=10)
            else:
                logits = head(features)
            loss = F.cross_entropy(logits, train_labels[indices], weight=weights)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite full-data training loss')
            loss.backward()
            parameters = [p for group in optimizer.param_groups for p in group['params']]
            grad = nn.utils.clip_grad_norm_(parameters, 3.0)
            if not torch.isfinite(grad):
                raise ValueError('Non-finite training gradient')
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        assert len(seen) == 3455
        head.eval()
        projection.eval()
        if blocks is not None:
            blocks.eval()
        with torch.inference_mode():
            if method == 'lora':
                outputs = []
                for offset in range(0, len(query), config['query_batch_size']):
                    ix = np.arange(offset, min(offset + config['query_batch_size'], len(query)))
                    tokens = read_tokens(val_tokens, ix, np.zeros(len(ix), dtype=int))
                    outputs.append(head(encode_tokens(blocks, norm, tokens)).softmax(-1)[:, 1])
                probabilities = torch.cat(outputs).cpu().numpy()
            elif method == 'protonet':
                probabilities = proto_logits(projection(train_original), train_labels, projection(query), scale=10).softmax(-1)[:, 1].cpu().numpy()
            else:
                probabilities = head(query).softmax(-1)[:, 1].cpu().numpy()
        result = metrics(val_labels.cpu().numpy(), probabilities)
        row = {'epoch': epoch, 'train_images_visited': len(seen), 'loss': total_loss / len(train_labels), 'seconds': time.monotonic() - start, **result}
        history.append(row)
        save_json(output / 'history.json', history)
        if result['macro_f1'] > best:
            best, best_epoch = result['macro_f1'], epoch
            checkpoint = {'method': method, 'epoch': epoch, 'train_images': len(train_labels), 'config': config, 'head': head.state_dict(), 'projection': projection.state_dict(), 'validation': result}
            if blocks is not None:
                checkpoint['adapters'] = {name: p.detach().cpu() for name, p in blocks.named_parameters() if p.requires_grad}
            temporary = output / 'best.partial.pt'
            torch.save(checkpoint, temporary)
            temporary.replace(output / 'best.pt')
            np.save(output / 'validation_scores.npy', probabilities)
        scheduler.step()
        print(f'{method} epoch {epoch}/{config["epochs"]}: loss={row["loss"]:.4f}, val macro-F1={result["macro_f1"]:.4f}, best={best:.4f}', flush=True)
        if epoch - best_epoch >= config['patience']:
            break
    save_json(output / 'training.json', {'status': 'passed', 'train_images': len(train_labels), 'best_epoch': best_epoch, 'epochs_completed': epoch, 'best_validation_macro_f1': best, 'coverage_every_epoch': all(r['train_images_visited'] == 3455 for r in history), 'memory': gpu_stats()})


def evaluate_test(method):
    config = configuration()
    output = output_directory() / method
    train_features, _, train_labels = load_arrays('train')
    query_features, query_tokens, labels = load_arrays('test')
    state = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    head = nn.Linear(384, 2).cuda()
    head.load_state_dict(state['head'])
    head.eval()
    projection = EpisodicProjection(hidden=config['projection_hidden']).cuda()
    projection.load_state_dict(state['projection'])
    projection.eval()
    with torch.inference_mode():
        if method == 'lora':
            _, backbone = load_backbone(config)
            backbone.requires_grad_(False)
            blocks, norm = install_lora(backbone, config)
            for name, parameter in blocks.named_parameters():
                if name in state['adapters']:
                    parameter.copy_(state['adapters'][name])
            blocks.eval()
            values = []
            for offset in range(0, len(labels), config['query_batch_size']):
                indices = np.arange(offset, min(offset + config['query_batch_size'], len(labels)))
                tokens = read_tokens(query_tokens, indices, np.zeros(len(indices), dtype=int))
                values.append(head(encode_tokens(blocks, norm, tokens)).softmax(-1)[:, 1])
            probabilities = torch.cat(values).cpu().numpy()
        elif method == 'protonet':
            probabilities = proto_logits(projection(train_features[:, 0]), train_labels, projection(query_features[:, 0]), scale=10).softmax(-1)[:, 1].cpu().numpy()
        else:
            probabilities = head(query_features[:, 0]).softmax(-1)[:, 1].cpu().numpy()
    np.save(output / 'test_scores.npy', probabilities)
    save_json(output / 'test.json', metrics(labels.cpu().numpy(), probabilities))


def main():
    config = configuration()
    output = output_directory()
    output.mkdir(parents=True, exist_ok=True)
    sources = ['configs/full_classification.json', 'scripts/run_full_classification.py', 'bloodcells/adaptation.py', 'bloodcells/stain.py', 'bloodcells/data.py', 'data/splits/cnmc_train.csv', 'data/splits/cnmc_val.csv', config['reference']]
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
    lock = output / 'protocol.lock.json'
    if lock.exists() and json.loads(lock.read_text()) != hashes:
        raise ValueError('Full-data protocol changed')
    save_json(lock, hashes)
    save_json(output / 'status.json', {'status': 'running', 'label_budget': 'full_train3455'})
    try:
        def run(stage, method=None):
            command = [sys.executable, 'scripts/run_full_classification.py', '--stage', stage]
            if method:
                command += ['--method', method]
            subprocess.run([sys.executable, 'scripts/monitor_remote_job.py', '--output', str(output / f'{stage}_{method or "features"}_memory.json'), '--', *command], cwd=ROOT, check=True)
        run('cache')
        methods = ['head_only', 'protonet', 'lora']
        for method in methods:
            if not (output / method / 'training.json').exists():
                run('train', method)
        selected = {method: hashlib.sha256((output / method / 'best.pt').read_bytes()).hexdigest() for method in methods}
        selection_path = output / 'selection.lock.json'
        if selection_path.exists() and json.loads(selection_path.read_text()) != selected:
            raise ValueError('Selected checkpoints changed')
        save_json(selection_path, selected)
        run('test_cache')
        for method in methods:
            if not (output / method / 'test.json').exists():
                run('test', method)
        subprocess.run([sys.executable, 'scripts/report_full_classification.py'], cwd=ROOT, check=True)
        save_json(output / 'status.json', {'status': 'passed', 'label_budget': 'full_train3455'})
    except Exception as error:
        save_json(output / 'status.json', {'status': 'failed', 'error': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['cache', 'train', 'test_cache', 'test'])
    parser.add_argument('--method', choices=['head_only', 'protonet', 'lora'])
    arguments = parser.parse_args()
    if arguments.stage:
        import setproctitle
        setproctitle.setproctitle(configuration()['process_name'])
        gpu_budget(configuration())
        if arguments.stage == 'cache':
            create_cache(['train', 'val'])
        elif arguments.stage == 'test_cache':
            create_cache(['test'])
        elif arguments.stage == 'train':
            train_branch(arguments.method)
        else:
            evaluate_test(arguments.method)
    else:
        main()
