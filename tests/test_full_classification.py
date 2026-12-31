import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/full_classification'


@unittest.skipUnless((ROOT / 'output/reports/full_classification.json').exists() and (OUT / 'cache/train.json').exists(),
                     'runs/full_classification not present (raw run outputs are not published)')
class FullClassificationArtifacts(unittest.TestCase):
    def test_all_training_images_used_and_patient_splits_are_disjoint(self):
        patients = {}
        for split, count in [('train', 3455), ('val', 3554), ('test', 3548)]:
            with (ROOT / f'data/splits/cnmc_{split}.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            meta = json.loads((OUT / 'cache' / f'{split}.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['sample_ids'], [r['sample_id'] for r in rows])
            self.assertEqual(meta['images'], count)
            self.assertLess(meta['parity_max_abs'], 1e-5)
            patients[split] = {r['patient_id'] for r in rows}
        self.assertFalse(patients['train'] & patients['val'])
        self.assertFalse(patients['train'] & patients['test'])
        for method in ['head_only', 'protonet', 'lora']:
            history = json.loads((OUT / method / 'history.json').read_text(encoding='utf-8'))
            self.assertTrue(all(r['train_images_visited'] == 3455 for r in history))

    def test_selected_weights_predictions_and_memory(self):
        report = json.loads((ROOT / 'output/reports/full_classification.json').read_text(encoding='utf-8'))
        self.assertEqual(report['supervision'], 'All retained C-NMC train labels, one seed')
        self.assertEqual(report['threshold'], .5)
        for row in report['results']:
            method = row['method']
            checkpoint = OUT / method / 'best.pt'
            self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), report['selection_checkpoint_sha256'][method])
            for split, count in [('validation', 3554), ('test', 3548)]:
                scores = np.load(OUT / method / f'{split}_scores.npy')
                self.assertEqual(scores.shape, (count,))
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(((scores >= 0) & (scores <= 1)).all())
            self.assertGreaterEqual(row['training']['epochs_completed'], row['training']['best_epoch'])
        for memory in report['memory']:
            self.assertEqual(memory['returncode'], 0)
            self.assertFalse(memory['limit_breached'])
            self.assertGreater(memory['samples'], 0)
            self.assertLess(memory['peak_process_memory_mib'] * 1024**2, 20_000_000_000)


if __name__ == '__main__':
    unittest.main()
