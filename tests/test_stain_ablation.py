import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
from bloodcells.stain import foreground_statistics, normalize_reinhard, color_views

ROOT = Path(__file__).resolve().parents[1]


class ColorProcessingTests(unittest.TestCase):
    def test_identity_reference_and_black_background(self):
        rng = np.random.default_rng(12)
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[4:28, 4:28] = rng.integers(45, 220, size=(24, 24, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        _, _, mask, (mean, std) = foreground_statistics(image)
        reference = {'mean_lab': mean.tolist(), 'std_lab': std.tolist()}
        result = np.asarray(normalize_reinhard(image, reference))
        self.assertTrue((result[~mask] == 0).all())
        self.assertLessEqual(int(np.abs(result.astype(int) - pixels.astype(int)).max()), 2)

    def test_constant_and_empty_images_stay_finite(self):
        reference = {'mean_lab': [50, 5, 5], 'std_lab': [15, 10, 10]}
        for color in ['black', 'purple']:
            result = np.asarray(normalize_reinhard(Image.new('RGB', (16, 16), color), reference))
            self.assertEqual(result.dtype, np.uint8)
            self.assertTrue(np.isfinite(result).all())
            if color == 'black':
                self.assertEqual(int(result.sum()), 0)

    def test_support_views_are_deterministic_and_preserve_background(self):
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[4:28, 4:28] = [110, 60, 150]
        image = Image.fromarray(pixels)
        first = color_views(image, 'sample', 7)
        second = color_views(image, 'sample', 7)
        self.assertEqual(len(first), 4)
        np.testing.assert_array_equal(np.asarray(first[0]), pixels)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            self.assertEqual(int(np.asarray(a)[0, 0].sum()), 0)
        self.assertTrue(any(not np.array_equal(np.asarray(view), pixels) for view in first[1:]))


@unittest.skipUnless((ROOT / 'runs/stain_ablation/evaluation.json').exists(), 'Ablation outputs absent')
class StainAblationArtifacts(unittest.TestCase):
    def test_reference_uses_train_only_and_normalized_features_are_finite(self):
        import csv
        output = ROOT / 'runs/stain_ablation'
        reference = json.loads((output / 'reference.json').read_text(encoding='utf-8'))
        with (ROOT / 'data/splits/cnmc_train.csv').open() as stream:
            expected = [row['sample_id'] for row in csv.DictReader(stream)]
        self.assertEqual(reference['sample_ids'], expected)
        self.assertFalse(reference['labels_used'])
        self.assertEqual(reference['images_used'], 3455)
        for mode in ['original', 'augmentation', 'reinhard', 'reinhard_augmentation']:
            for split, count in [('train', 3455), ('val', 3554)]:
                data = np.load(output / mode / f'{split}_features.npz')
                self.assertEqual(data['features'].shape, (count, 384))
                self.assertTrue(np.isfinite(data['features']).all())
                np.testing.assert_allclose(np.linalg.norm(data['features'], axis=1), 1, atol=1e-5)

    def test_all_modes_have_same_episodes_and_query(self):
        output = ROOT / 'runs/stain_ablation'
        result = json.loads((output / 'evaluation.json').read_text(encoding='utf-8'))
        self.assertFalse(result['test_used'])
        self.assertFalse(result['external_used'])
        self.assertEqual(len(result['summary']), 16)
        baseline = np.load(output / 'original/validation_scores.npz')
        for mode in ['augmentation', 'reinhard', 'reinhard_augmentation']:
            data = np.load(output / mode / 'validation_scores.npz')
            np.testing.assert_array_equal(data['episodes'], baseline['episodes'])
            np.testing.assert_array_equal(data['sample_ids'], baseline['sample_ids'])
            self.assertEqual(data['scores'].shape, (1200, 3554))
        memory = json.loads((output / 'process_memory.json').read_text(encoding='utf-8'))
        self.assertEqual(memory['returncode'], 0)
        self.assertFalse(memory['limit_breached'])
        self.assertGreater(memory['samples'], 0)
        self.assertLess(memory['peak_process_memory_mib'] * 1024 ** 2, 20_000_000_000)


if __name__ == '__main__':
    unittest.main()
