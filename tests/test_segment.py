import unittest

import numpy as np
from PIL import Image, ImageDraw

from bloodcells.segment import cell_mask, crop_to_cell, isolate_cell
from bloodcells.stain import foreground_statistics, normalize_reinhard


def smear():
    """Bright plasma, pale red cells, one stained leukocyte in the centre."""
    image = Image.new('RGB', (400, 400), (236, 232, 228))
    draw = ImageDraw.Draw(image)
    for x, y in [(60, 60), (340, 70), (60, 330), (335, 340)]:
        draw.ellipse((x-40, y-40, x+40, y+40), fill=(200, 165, 180))
    draw.ellipse((130, 130, 270, 270), fill=(165, 150, 215))  # cytoplasm
    draw.ellipse((150, 150, 250, 250), fill=(105, 25, 175))  # nucleus
    return image


class SegmentationTests(unittest.TestCase):
    def test_whole_image_foreground_bug_is_removed_by_isolation(self):
        image = smear()
        self.assertEqual(float(foreground_statistics(image)[2].mean()), 1.)
        isolated, found = isolate_cell(image)
        self.assertTrue(found)
        self.assertLess(float(foreground_statistics(isolated)[2].mean()), .15)

    def test_mask_keeps_the_cell_and_drops_red_cells_and_plasma(self):
        mask = cell_mask(smear())
        self.assertTrue(mask[200, 200])
        self.assertTrue(mask[200, 140])
        for y, x in [(60, 60), (330, 60), (5, 200), (200, 310)]:
            self.assertFalse(mask[y, x])

    def test_reinhard_after_isolation_keeps_background_black(self):
        reference = {'mean_lab': [18.9, 27.7, -22.6], 'std_lab': [3.9, 2.8, 3.3]}
        result = np.asarray(normalize_reinhard(isolate_cell(smear())[0], reference))
        self.assertEqual(int(result[5, 5].sum()), 0)
        self.assertGreater(int(result[200, 200].sum()), 0)

    def test_unstained_image_is_reported_and_unchanged(self):
        image = Image.new('RGB', (64, 64), (230, 230, 230))
        result, found = isolate_cell(image)
        self.assertFalse(found)
        np.testing.assert_array_equal(np.asarray(result), np.asarray(image))

    def test_crop_removes_absolute_size(self):
        shares = []
        for radius in [40, 90]:
            image = Image.new('RGB', (450, 450))
            ImageDraw.Draw(image).ellipse((225-radius, 225-radius, 225+radius, 225+radius), fill=(90, 40, 120))
            shares.append(float((np.asarray(crop_to_cell(image)).max(-1) > 15).mean()))
        self.assertAlmostEqual(shares[0], shares[1], delta=.02)


if __name__ == '__main__':
    unittest.main()
