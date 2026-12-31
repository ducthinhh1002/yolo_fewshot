"""DE-ViT on the same cell-classification task as cosine/head, with identical supports and queries.

Prototypes for 'hem' and 'ALL' are mean DE-ViT patch features inside the cell mask of the K
support cells of canonical trials 0-4. Each query image is scored by the highest detection
score of each class: p(ALL) = s_ALL / (s_ALL + s_hem). The official checkpoint is not
fine-tuned. Cosine prototype and a linear head on frozen DINOv2 (same support, same query,
same Reinhard preprocessing) are computed alongside for a paired comparison.

Also: --bccd reproduces the earlier server number (BCCD val, trial 0) to verify the
Windows port before any classification run.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor/devit'
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(VENDOR))
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
# The compiled extension only serves rotated boxes and deformable convolutions, which DE-ViT
# does not call. Any call into this stub raises AttributeError instead of silently differing.
sys.modules.setdefault('detectron2._C', types.ModuleType('detectron2._C'))
import numpy as np
import torch

_STUB = torch.library.Library('detectron2', 'DEF')
_STUB.define('nms_rotated(Tensor dets, Tensor scores, float iou_threshold) -> Tensor')


def _rotated_unavailable(dets, scores, iou_threshold):
    raise NotImplementedError('Rotated NMS needs the compiled detectron2 extension; DE-ViT should not call it')


for _key in ['CPU', 'CUDA']:
    _STUB.impl('nms_rotated', _rotated_unavailable, _key)
from torch.nn import functional as F
from PIL import Image

OUT = ROOT / 'runs/devit_classification'
CHECKPOINT = ROOT / 'models/devit/vits_0089999.pth'
TRIALS, SHOTS, QUERY_PER_SET = [0, 1, 2, 3, 4], [1, 5, 10, 20], 500
# DE-ViT runs at about 0.5 s/image on an RTX 4060 Laptop. Default: the reduced first run.
# --full: all four shots and 500 images per set, written to runs/devit_classification_full.
CLASSIFICATION_SHOTS, CLASSIFICATION_QUERY_PER_SET = [1, 5, 20], 200


def check_battery():
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [('ac', ctypes.c_byte), ('flag', ctypes.c_byte), ('percent', ctypes.c_ubyte),
                    ('saver', ctypes.c_byte), ('life', ctypes.c_ulong), ('full', ctypes.c_ulong)]
    status = Status()
    if sys.platform == 'win32' and ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) \
            and status.ac == 0 and status.percent <= 30:
        raise SystemExit(f'On battery at {status.percent}%: stopped. Plug in and rerun to resume.')


def build(names, extra):
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from lib.categories import SEEN_CLS_DICT, ALL_CLS_DICT
    weights = ROOT / 'models/devit'
    reference = [torch.load(weights/n, map_location='cpu', weights_only=False)
                 for n in ['fs_coco14_base_train.vits14.pkl', 'fs_coco_trainval_novel_10shot.vits14.pkl']]
    labels = reference[0]['label_names'] + reference[1]['label_names'] + names
    prototypes = torch.cat([p['prototypes'] for p in reference] + [reference[0]['prototypes'][:1]]*len(names))
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / f'prototypes_{extra}.pth'
    torch.save({'prototypes': prototypes, 'label_names': labels}, file)
    SEEN_CLS_DICT[extra], ALL_CLS_DICT[extra] = names, labels
    cfg = get_cfg()
    cfg.merge_from_file(str(VENDOR/'configs/few-shot/vits_shot10.yaml'))
    cfg.MODEL.DEVICE = 'cuda'
    cfg.MODEL.WEIGHTS = str(CHECKPOINT)
    cfg.DE.CLASS_PROTOTYPES = str(file)
    cfg.DE.BG_PROTOTYPES = str(weights/'background_prototypes.vits14.pth')
    cfg.DE.OFFLINE_RPN_CONFIG = str(VENDOR/'configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml')
    cfg.DE.OFFLINE_RPN_POST_NMS_TOPK_TEST = 100
    cfg.DATASETS.TRAIN, cfg.DATASETS.TEST = (extra,), ()
    cfg.TEST.DETECTIONS_PER_IMAGE = 50
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = .01
    model = build_model(cfg).eval()
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)['model']
    state = {k: v for k, v in state.items() if k not in ['train_class_weight', 'test_class_weight']}
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if k not in ['train_class_weight', 'test_class_weight']]
    if missing or result.unexpected_keys:
        raise ValueError(f'Unloaded detector weights: {missing} {result.unexpected_keys}')
    return model, labels


def tensor(image):
    array = np.asarray(image.convert('RGB')).copy()
    h, w = array.shape[:2]
    scale = min(480/min(h, w), 640/max(h, w))
    t = torch.from_numpy(array).permute(2, 0, 1).float().cuda()
    return F.interpolate(t[None], size=(round(h*scale), round(w*scale)), mode='bilinear', align_corners=False)[0], (h, w)


@torch.inference_mode()
def prototype(model, image, mask):
    """Mean of DE-ViT ViT-S patch features under a (soft) mask, as the author's tools do."""
    t, (h, w) = tensor(image)
    mean = torch.tensor([123.675, 116.28, 103.53], device='cuda')[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device='cuda')[:, None, None]
    nh, nw = t.shape[1:]
    x = F.interpolate(((t-mean)/std)[None], size=(max(14, round(nh/14)*14), max(14, round(nw/14)*14)), mode='bicubic', align_corners=False)
    patch = model.backbone(x)[model.vit_feat_name][0]
    m = F.interpolate(torch.from_numpy(mask.astype('float32'))[None, None].cuda(), size=patch.shape[1:], mode='bilinear', align_corners=False)[0]
    token = (patch.float()*m).flatten(1).sum(1) / m.sum().clamp_min(1e-6)
    if not torch.isfinite(token).all():
        raise ValueError('Invalid prototype')
    return token


@torch.inference_mode()
def detect(model, image, labels, wanted):
    t, (h, w) = tensor(image)
    prediction = model([{'image': t, 'height': h, 'width': w}])[0]['instances'].to('cpu')
    scores = {}
    for name in wanted:
        keep = prediction.pred_classes == labels.index(name)
        scores[name] = (prediction.pred_boxes.tensor[keep].tolist(), prediction.scores[keep].tolist())
    return scores


def bccd():
    """Reproduce runs/week21 DE-ViT on BCCD val, trial 0 (server AP50 at 20-shot: 44.61%)."""
    from bloodcells.data import read_manifest
    from scripts.analyze_errors import match_boxes
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    model, labels = build(['WBC'], 'bccd_devit')
    boxes = {}
    with (ROOT/'data/manifests/bccd_boxes.csv').open(encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            boxes.setdefault(r['sample_id'], []).append([float(r[k]) for k in ['xmin', 'ymin', 'xmax', 'ymax']])
    train = {r['sample_id']: r for r in read_manifest('data/splits/bccd_train.csv')}
    query = read_manifest('data/splits/bccd_val.csv')
    episodes = [json.loads(l) for l in (ROOT/'data/episodes/detection.jsonl').read_text(encoding='utf-8').splitlines()]
    episodes = {e['shots_per_class']: e for e in episodes if e['trial'] == 0}
    tokens = {}
    for sample in episodes[20]['support_ids']:
        image = Image.open(ROOT/train[sample]['path']).convert('RGB')
        mask = np.zeros((image.height, image.width), bool)
        x1, y1, x2, y2 = boxes[sample][0]
        mask[int(y1):int(y2), int(x1):int(x2)] = True
        tokens[sample] = prototype(model, image, mask)
    ids = {r['sample_id']: i+1 for i, r in enumerate(query)}
    truth = {'info': {}, 'categories': [{'id': 1, 'name': 'WBC'}], 'annotations': [],
             'images': [{'id': ids[r['sample_id']], 'width': int(r['width']), 'height': int(r['height'])} for r in query]}
    for r in query:
        for x1, y1, x2, y2 in boxes.get(r['sample_id'], []):
            truth['annotations'].append({'id': len(truth['annotations'])+1, 'image_id': ids[r['sample_id']], 'category_id': 1,
                                         'bbox': [x1, y1, x2-x1, y2-y1], 'area': (x2-x1)*(y2-y1), 'iscrowd': 0})
    coco = COCO()
    coco.dataset = truth
    coco.createIndex()
    results = {}
    for k in SHOTS:
        model.test_class_weight[-1].copy_(F.normalize(torch.stack([tokens[s] for s in episodes[k]['support_ids']]).mean(0), dim=0))
        began, detections = time.monotonic(), []
        for r in query:
            found, scores = detect(model, Image.open(ROOT/r['path']), labels, ['WBC'])['WBC']
            detections += [{'image_id': ids[r['sample_id']], 'category_id': 1, 'bbox': [a, b, c-a, d-b], 'score': s}
                           for (a, b, c, d), s in zip(found, scores)]
        evaluation = COCOeval(coco, coco.loadRes(detections), 'bbox')
        evaluation.evaluate(); evaluation.accumulate(); evaluation.summarize()
        results[k] = {'ap50': float(evaluation.stats[1]), 'ap50_95': float(evaluation.stats[0]),
                      'seconds_per_image': (time.monotonic()-began)/len(query)}
        print(f'BCCD val trial0 {k}-shot: AP50={100*results[k]["ap50"]:.2f}% AP50-95={100*results[k]["ap50_95"]:.2f}% '
              f'{results[k]["seconds_per_image"]:.3f}s/image', flush=True)
    server = {1: .2824, 5: .3988, 10: .4267, 20: .4461}
    (OUT/'bccd_reproduction.json').write_text(json.dumps({'local': results, 'server_week21_ap50': server}, indent=2), encoding='utf-8')


def classification(full=False):
    global OUT, CLASSIFICATION_SHOTS, CLASSIFICATION_QUERY_PER_SET
    if full:
        OUT, CLASSIFICATION_SHOTS, CLASSIFICATION_QUERY_PER_SET = ROOT / 'runs/devit_classification_full', SHOTS, QUERY_PER_SET
    from bloodcells.data import read_manifest
    from bloodcells.segment import isolate_cell
    from bloodcells.stain import normalize_reinhard
    from scripts.evaluate_predictions import metrics
    reference = json.loads((ROOT/'runs/local_crosssource/reference.json').read_text(encoding='utf-8'))
    names = ['hem', 'ALL']
    model, labels = build(names, 'cnmc_devit')
    train = read_manifest('data/splits/cnmc_train.csv')
    index = {r['sample_id']: i for i, r in enumerate(train)}
    episodes = [json.loads(l) for l in (ROOT/'data/episodes/classification.jsonl').read_text(encoding='utf-8').splitlines()]
    episodes = [e for e in episodes if e['trial'] in TRIALS and e['shots_per_class'] in CLASSIFICATION_SHOTS]
    rng = np.random.default_rng(20261129)
    queries = {}
    for name, manifest in [('cnmc_test', 'data/splits/cnmc_test.csv'), ('aml', 'data/splits/aml_external_test.csv')]:
        rows = read_manifest(manifest)
        y = np.array([int(r['label']) for r in rows])
        chosen = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), CLASSIFICATION_QUERY_PER_SET//2, replace=False) for c in [0, 1]]))
        queries[name] = (chosen, [rows[i] for i in chosen], y[chosen])

    def prepare(row, bright):
        image = Image.open(ROOT/row['path']).convert('RGB')
        if bright:
            image, _ = isolate_cell(image)
        return normalize_reinhard(image, reference)

    tokens = {}
    for sample in {s for e in episodes for s in e['support_ids']}:
        image = prepare(train[index[sample]], False)
        tokens[sample] = prototype(model, image, np.asarray(image).max(-1) > 15)
    images = {name: [prepare(r, name == 'aml') for r in rows] for name, (_, rows, _) in queries.items()}

    # Paired references on identical supports/queries: frozen DINOv2 features from the local run.
    bank = torch.from_numpy(np.load(ROOT/'runs/local_crosssource/cache/reinhard/train_features.npy')[:, 0]).cuda()
    features = {'cnmc_test': np.load(ROOT/'runs/local_crosssource/features/test_reinhard.npy'),
                'aml': np.load(ROOT/'runs/local_crosssource/features/aml_segmented_reinhard.npy')}
    path = OUT / 'classification.json'
    records = json.loads(path.read_text(encoding='utf-8'))['records'] if path.exists() else []
    done = {(r['trial'], r['shots_per_class']) for r in records}
    began = time.monotonic()
    for episode in episodes:
        k, trial = episode['shots_per_class'], episode['trial']
        if (trial, k) in done:
            continue
        check_battery()
        support = episode['support_ids']
        for c in range(2):
            model.test_class_weight[-2+c].copy_(F.normalize(torch.stack([tokens[s] for s in support[c*k:(c+1)*k]]).mean(0), dim=0))
        ix = torch.tensor([index[s] for s in support], device='cuda')
        centres = F.normalize(torch.stack([bank[ix[:k]].mean(0), bank[ix[k:]].mean(0)]), dim=-1)
        head = torch.nn.Parameter(centres.clone())
        optimizer = torch.optim.Adam([head], lr=.005)
        target = torch.tensor([0]*k + [1]*k, device='cuda')
        for _ in range(15):  # recipe of the earlier few-shot head-only control
            optimizer.zero_grad()
            F.cross_entropy(10*bank[ix] @ F.normalize(head, dim=-1).T, target).backward()
            optimizer.step()
        for name, (chosen, rows, y) in queries.items():
            scores, empty = [], 0
            for image in images[name]:
                found = detect(model, image, labels, names)
                s = [max(found[n][1], default=0.) for n in names]
                empty += sum(s) == 0
                scores.append((s[1]+1e-6) / (s[0]+s[1]+2e-6))
            q = torch.from_numpy(features[name][chosen]).cuda()
            with torch.no_grad():
                cosine = (10*q @ centres.T).softmax(-1)[:, 1].cpu().numpy()
                linear = (10*q @ F.normalize(head, dim=-1).T).softmax(-1)[:, 1].cpu().numpy()
            for method, p in [('DE-ViT', np.array(scores)), ('cosine prototype', cosine), ('linear head', linear)]:
                records.append({'set': name, 'trial': trial, 'shots_per_class': k, 'method': method,
                                'images_without_detection': int(empty) if method == 'DE-ViT' else 0, **metrics(y, p)})
        print(f'trial {trial} {k}-shot done, {time.monotonic()-began:.0f}s', flush=True)
        (OUT/'classification.json').write_text(json.dumps({'trials': TRIALS, 'query_per_set': CLASSIFICATION_QUERY_PER_SET,
                                                            'records': records}, indent=2), encoding='utf-8')
    summary = {}
    for r in records:
        summary.setdefault((r['set'], r['method'], r['shots_per_class']), []).append(r)
    for (s, m, k), group in sorted(summary.items()):
        f1 = [g['macro_f1'] for g in group]
        print(f'{s:9} {m:17} {k:2}-shot F1={100*np.mean(f1):.2f}±{100*np.std(f1, ddof=1):.2f} '
              f'se={100*np.mean([g["sensitivity"] for g in group]):.1f} sp={100*np.mean([g["specificity"] for g in group]):.1f} '
              f'auc={100*np.mean([g["auroc"] for g in group]):.1f} no-detection={np.mean([g["images_without_detection"] for g in group]):.1f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bccd', action='store_true')
    parser.add_argument('--full', action='store_true')
    arguments = parser.parse_args()
    bccd() if arguments.bccd else classification(arguments.full)
