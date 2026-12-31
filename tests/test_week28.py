import unittest
import numpy as np
from PIL import Image
from scripts.run_week28_quality import partitions,f1,sigmoid,color_image



class QualityProtocolTests(unittest.TestCase):
    def test_patient_groups_remain_disjoint_and_stratified(self):
        rows=[{'patient_id':f'{label}-{p}','label':str(label)} for label in [0,1] for p in range(5) for _ in range(p+1)]
        mask,info=partitions(rows)
        self.assertFalse(set(info['selection_patients'])&set(info['evaluation_patients']))
        for selection in [mask,~mask]:
            self.assertEqual({int(r['label']) for r,m in zip(rows,selection) if m},{0,1})
        np.testing.assert_array_equal(mask,partitions(rows)[0])

    def test_temperature_does_not_change_half_threshold_decisions(self):
        logits=np.array([-100,-1,0,1,100.])
        for temperature in [.05,1,20]:
            np.testing.assert_array_equal(sigmoid(logits/temperature)>=.5,logits>=0)
        np.testing.assert_allclose(f1([0,1],[[.1,.9],[.9,.1]]),[1,0])

    def test_color_transform_preserves_black_background(self):
        a=np.zeros((8,8,3),dtype='uint8');a[2:6,2:6]=[50,100,200]
        for mode in ['grayscale','gray_world_foreground']:
            transformed=np.array(color_image(Image.fromarray(a),mode))
            self.assertEqual(int(transformed[0,0].sum()),0)
            self.assertEqual(transformed.shape,a.shape)


if __name__=='__main__':unittest.main()
