import unittest

import numpy as np
import torch

from scripts import run_v11


class V11Protocol(unittest.TestCase):
    def test_eight_dihedral_views_are_distinct(self):
        x = torch.arange(16.).reshape(1, 4, 4)
        views = {tuple(run_v11.d8(x, k).flatten().tolist()) for k in range(8)}
        self.assertEqual(len(views), 8)
        self.assertTrue(torch.equal(run_v11.d8(x, 0), x))

    def test_folds_keep_patients_apart(self):
        rows = run_v11.rows_of('trainval')
        groups = np.array([r['patient_id'] for r in rows])
        held = []
        for split in run_v11.folds():
            parts = [set(groups[split[k]]) for k in ['train', 'stop', 'held']]
            self.assertFalse(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
            labels = run_v11.labels_of('trainval')
            for key in ['train', 'stop', 'held']:
                self.assertEqual(set(labels[split[key]]), {0, 1})
            held.extend(split['held'])
        self.assertEqual(sorted(held), list(range(len(rows))))

    def test_preliminary_labels_are_sealed_until_lock(self):
        if (run_v11.OUT / 'final.lock.json').exists():
            self.skipTest('Lock already created')
        with self.assertRaises(RuntimeError):
            run_v11.labels_of('cnmc_prelim')

    def test_threshold_evaluation(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, .4, .45, .9])
        self.assertEqual(run_v11.evaluate(y, p, .5)['tp'], 1)
        self.assertEqual(run_v11.evaluate(y, p, .42)['tp'], 2)
        self.assertEqual(run_v11.evaluate(y, p, .42)['auroc'], 1.)


if __name__ == '__main__':
    unittest.main()
