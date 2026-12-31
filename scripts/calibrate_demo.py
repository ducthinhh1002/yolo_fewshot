"""Temperature-scale the demo classifiers on C-NMC validation; check calibration on test sets.

Temperature does not move the 0.5 decision boundary, so labels and every reported
classification metric stay unchanged. Only the confidence becomes interpretable.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from bloodcells.data import read_manifest

RUN = ROOT / 'runs/local_crosssource'
MODEL = RUN / 'models/reinhard_aug/20261115'


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1-1e-6)
    return np.log(p / (1-p))


def calibration(y, p, bins=15):
    y, p = np.asarray(y), np.asarray(p, float)
    confidence = np.maximum(p, 1-p)
    correct = (p >= .5) == (y == 1)
    edges = np.linspace(.5, 1, bins+1)
    index = np.clip(np.digitize(confidence, edges) - 1, 0, bins-1)
    ece = sum(abs(correct[index == b].mean() - confidence[index == b].mean()) * (index == b).mean()
              for b in range(bins) if (index == b).any())
    q = np.clip(p, 1e-6, 1-1e-6)
    return {'ece': float(ece), 'brier': float(((p - y)**2).mean()),
            'nll': float(-(y*np.log(q) + (1-y)*np.log(1-q)).mean()),
            'mean_confidence': float(confidence.mean()), 'accuracy': float(correct.mean()),
            'reliability': [{'confidence': float(confidence[index == b].mean()), 'accuracy': float(correct[index == b].mean()),
                             'images': int((index == b).sum())} for b in range(bins) if (index == b).any()]}


def fit_temperature(y, z):
    grid = np.exp(np.linspace(np.log(.05), np.log(20), 400))
    def nll(t):
        q = np.clip(1/(1+np.exp(-z/t)), 1e-7, 1-1e-7)
        return -(y*np.log(q) + (1-y)*np.log(1-q)).mean()
    best = grid[np.argmin([nll(t) for t in grid])]
    if best in (grid[0], grid[-1]):
        raise ValueError('Temperature at the edge of the search grid')
    return float(best)


def main():
    y_val = np.array([int(r['label']) for r in read_manifest('data/splits/cnmc_val.csv')])
    y_train = np.array([int(r['label']) for r in read_manifest('data/splits/cnmc_train.csv')])
    views = np.load(RUN / 'cache/reinhard/train_features.npy')
    support = views.mean(1)
    support /= np.linalg.norm(support, axis=1, keepdims=True)
    centres = np.stack([support[y_train == c].mean(0) for c in [0, 1]])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    val_cosine = 10 * np.load(RUN / 'cache/reinhard/val_features.npy')[:, 0] @ centres.T
    validation = {'lora': logit(np.load(MODEL / 'lora/val_scores.npy')),
                  'protonet': logit(np.load(MODEL / 'protonet/val_scores.npy')),
                  'baseline': val_cosine[:, 1] - val_cosine[:, 0]}
    held_out = {}
    for name in ['cnmc_test', 'cnmc_prelim']:
        data = np.load(ROOT / f'runs/v11/{name}_scores.npz')
        held_out[name] = (data['labels'], logit(data['previous'][:, 0]))  # same LoRA as the demo, single view
    result = {'method': 'temperature scaling fitted on C-NMC validation (NLL); decisions at 0.5 unchanged', 'models': {}}
    for method, z in validation.items():
        t = fit_temperature(y_val, z)
        entry = {'temperature': t, 'validation_before': calibration(y_val, 1/(1+np.exp(-z))),
                 'validation_after': calibration(y_val, 1/(1+np.exp(-z/t)))}
        if method == 'lora':
            for name, (y, zz) in held_out.items():
                entry[f'{name}_before'] = calibration(y, 1/(1+np.exp(-zz)))
                entry[f'{name}_after'] = calibration(y, 1/(1+np.exp(-zz/t)))
        result['models'][method] = entry
    areas = np.load(ROOT / 'runs/v11/trainval_sizes.npy')[:, 0]
    result['training_cell_area'] = {'p01': float(np.quantile(areas, .01)), 'p99': float(np.quantile(areas, .99)),
                                    'unit': 'fraction of the 450x450 C-NMC frame covered by the cell'}
    (RUN / 'demo_calibration.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    for method, entry in result['models'].items():
        print(method, 'T=%.3f' % entry['temperature'], {k: {m: round(v[m], 4) for m in ['ece', 'brier', 'nll', 'mean_confidence', 'accuracy']}
                                                       for k, v in entry.items() if k != 'temperature'})
    print(result['training_cell_area'])


if __name__ == '__main__':
    main()
