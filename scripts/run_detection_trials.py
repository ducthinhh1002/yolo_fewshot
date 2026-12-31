"""YOLO K-shot and DE-ViT on BCCD test over 30 canonical support trials (local GPU, resumable).

Same protocol as the earlier 5-trial server run (configs/detection23.json): K support images
with exactly K WBC boxes, generic YOLO11n initialisation, 15 epochs, last checkpoint, no
validation during training; DE-ViT official checkpoint with a WBC prototype from the support
boxes. Query: all 72 BCCD test images, COCO AP with score floor 0.01 and at most 50 boxes.
BCCD test was inspected before, so this is a follow-up on support variability.
"""
import csv
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_devit_classification import build, prototype, detect, check_battery  # registers the DE-ViT stubs
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from bloodcells.data import read_manifest
from scripts.analyze_errors import match_boxes

OUT = ROOT / 'runs/detection_trials'
TRIALS, SHOTS = range(30), [1, 5, 10, 20]
CONFIG = json.loads((ROOT / 'configs/detection23.json').read_text(encoding='utf-8'))


def boxes():
    found = {}
    with (ROOT / 'data/manifests/bccd_boxes.csv').open(encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            found.setdefault(r['sample_id'], []).append([float(r[k]) for k in ['xmin', 'ymin', 'xmax', 'ymax']])
    return found


def evaluate(query, truth, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = {r['sample_id']: i+1 for i, r in enumerate(query)}
    data = {'info': {}, 'categories': [{'id': 1, 'name': 'WBC'}], 'annotations': [],
            'images': [{'id': ids[r['sample_id']], 'width': int(r['width']), 'height': int(r['height'])} for r in query]}
    for r in query:
        for x1, y1, x2, y2 in truth.get(r['sample_id'], []):
            data['annotations'].append({'id': len(data['annotations'])+1, 'image_id': ids[r['sample_id']], 'category_id': 1,
                                        'bbox': [x1, y1, x2-x1, y2-y1], 'area': (x2-x1)*(y2-y1), 'iscrowd': 0})
    coco = COCO()
    coco.dataset = data
    coco.createIndex()
    detections, tp, fp, fn = [], 0, 0, 0
    for r in query:
        found, scores = predictions[r['sample_id']]
        detections += [{'image_id': ids[r['sample_id']], 'category_id': 1, 'bbox': [a, b, c-a, d-b], 'score': s}
                       for (a, b, c, d), s in zip(found, scores)]
        matched, false, missed = match_boxes([b + [s] for b, s in zip(found, scores) if s >= .25], truth.get(r['sample_id'], []), .5)
        tp, fp, fn = tp + len(matched), fp + len(false), fn + len(missed)
    if not detections:
        return {'ap50': 0., 'ap50_95': 0., 'tp': tp, 'fp': fp, 'fn': fn}
    evaluation = COCOeval(coco, coco.loadRes(detections), 'bbox')
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    return {'ap50': float(evaluation.stats[1]), 'ap50_95': float(evaluation.stats[0]), 'tp': tp, 'fp': fp, 'fn': fn}


def yolo(trial, k, support, train, query):
    from ultralytics import YOLO
    folder = OUT / 'yolo' / f'trial{trial}_{k}shot'
    shutil.rmtree(folder, ignore_errors=True)
    for split, rows in [('train', [train[s] for s in support]), ('val', read_manifest('data/splits/bccd_val.csv'))]:
        for kind in ['images', 'labels']:
            (folder / kind / split).mkdir(parents=True, exist_ok=True)
        for row in rows:
            source = ROOT / row['path']
            shutil.copy2(source, folder / 'images' / split / source.name)
            shutil.copy2(ROOT / 'data/processed/bccd/labels' / split / (source.stem + '.txt'), folder / 'labels' / split / (source.stem + '.txt'))
    (folder / 'dataset.yaml').write_text(f'path: {folder.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: WBC\n', encoding='utf-8')
    model = YOLO(str(ROOT / 'models/yolo11n.pt'))
    model.train(data=str(folder / 'dataset.yaml'), epochs=CONFIG['yolo_epochs'], patience=0, imgsz=CONFIG['yolo_image_size'],
                batch=CONFIG['yolo_batch'], workers=0, device=0, seed=CONFIG['seed'], amp=False, plots=False,
                project=str(folder), name='fit', exist_ok=True, verbose=False, val=False)
    model = YOLO(str(Path(model.trainer.last)))
    predictions = {}
    for row in query:
        p = model.predict(str(ROOT / row['path']), imgsz=CONFIG['yolo_image_size'], conf=CONFIG['score_threshold'],
                          max_det=CONFIG['detections_per_image'], device=0, verbose=False)[0]
        predictions[row['sample_id']] = (p.boxes.xyxy.cpu().tolist(), p.boxes.conf.cpu().tolist())
    shutil.rmtree(folder / 'images', ignore_errors=True)  # copies only; keep weights and logs
    return predictions


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'records.json'
    records = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    done = {(r['method'], r['trial'], r['shots_per_class']) for r in records}
    truth = boxes()
    train = {r['sample_id']: r for r in read_manifest('data/splits/bccd_train.csv')}
    query = read_manifest('data/splits/bccd_test.csv')
    episodes = {(e['trial'], e['shots_per_class']): e for e in
                map(json.loads, (ROOT / 'data/episodes/detection.jsonl').read_text(encoding='utf-8').splitlines())}
    model, labels = build(['WBC'], 'bccd_devit')
    began = time.monotonic()
    for trial in TRIALS:
        for k in SHOTS:
            support = episodes[trial, k]['support_ids']
            assert len(support) == k and all(len(truth[s]) == 1 for s in support)
            for method in ['yolo_matched', 'devit']:
                if (method, trial, k) in done:
                    continue
                check_battery()
                start = time.monotonic()
                if method == 'devit':
                    tokens = []
                    for s in support:
                        image = Image.open(ROOT / train[s]['path']).convert('RGB')
                        mask = np.zeros((image.height, image.width), bool)
                        x1, y1, x2, y2 = truth[s][0]
                        mask[int(y1):int(y2), int(x1):int(x2)] = True
                        tokens.append(prototype(model, image, mask))
                    model.test_class_weight[-1].copy_(F.normalize(torch.stack(tokens).mean(0), dim=0))
                    predictions = {r['sample_id']: detect(model, Image.open(ROOT / r['path']), labels, ['WBC'])['WBC'] for r in query}
                else:
                    predictions = yolo(trial, k, support, train, query)
                records.append({'method': method, 'trial': trial, 'shots_per_class': k, 'support_ids': support,
                                'seconds': time.monotonic() - start, **evaluate(query, truth, predictions)})
                path.write_text(json.dumps(records, indent=1), encoding='utf-8')
                r = records[-1]
                print(f'trial {trial:2} {k:2}-shot {method:12} AP50={100*r["ap50"]:.2f} TP/FP/FN={r["tp"]}/{r["fp"]}/{r["fn"]} '
                      f'{r["seconds"]:.0f}s total {(time.monotonic()-began)/60:.0f} min', flush=True)


if __name__ == '__main__':
    main()
