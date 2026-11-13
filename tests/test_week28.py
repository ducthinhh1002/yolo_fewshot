import unittest
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scripts.run_week28_quality import partitions,f1,sigmoid,color_image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/week28'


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


@unittest.skipUnless((ROOT/'output/reports/week28_server.json').exists(),'Week28 experiments not yet complete')
class QualityArtifacts(unittest.TestCase):
    def test_selection_evaluation_patients_and_trials_are_disjoint(self):
        p=json.loads((OUT/'development_partition.json').read_text())
        for key in ['patients','sample_ids','trials']:
            a,b=set(p['selection_'+key]),set(p['evaluation_'+key])
            self.assertTrue(a);self.assertTrue(b);self.assertFalse(a&b)
        self.assertEqual(len(p['selection_sample_ids'])+len(p['evaluation_sample_ids']),3554)

    def test_calibration_and_color_complete_without_test(self):
        c=json.loads((OUT/'calibration.json').read_text())
        self.assertEqual(len(c['records']),16);self.assertFalse(c['test_used'])
        for r in c['records']:
            self.assertEqual(r['selection_trials'],50);self.assertEqual(r['evaluation_trials'],250)
            self.assertGreater(r['temperature'],0)
            self.assertAlmostEqual(r['raw']['macro_f1_mean'],r['temperature_only']['macro_f1_mean'],places=12)
            for stage in ['raw','temperature_only','selected_threshold']:
                self.assertTrue(all(np.isfinite(v) for v in r[stage].values()))
        color=json.loads((OUT/'color.json').read_text())
        self.assertEqual(len(color['records']),12);self.assertFalse(color['test_used'])
        for r in color['records']:
            self.assertEqual(r['selection']['trials'],50);self.assertEqual(r['evaluation']['trials'],250)
        for mode in ['grayscale','gray_world_foreground']:
            for split,count in [('train',3455),('val',3554)]:
                z=np.load(OUT/f'{mode}_{split}_features.npz')
                self.assertEqual(z['features'].shape,(count,384))
                self.assertTrue(np.isfinite(z['features']).all())
                np.testing.assert_allclose(np.linalg.norm(z['features'],axis=1),1,atol=1e-5)

    def test_five_paired_detection_trials_and_memory_limits(self):
        report=json.loads((ROOT/'output/reports/week28_server.json').read_text())
        self.assertEqual(report['status'],'passed');self.assertFalse(report['test_used'])
        self.assertEqual(len(report['detection_trials']),40)
        self.assertEqual(len(report['detection_summary']),8)
        for r in report['memory']:
            self.assertFalse(r['limit_breached']);self.assertEqual(r['returncode'],0)
            self.assertLess(r['peak_process_memory_mib']*1024**2,20_000_000_000)
        for trial in range(5):
            a=json.loads((ROOT/'runs/week21/devit/result.json' if trial==0 else OUT/f'detection/trial{trial}/devit/result.json').read_text())
            b=json.loads((OUT/f'detection_final15/trial{trial}/yolo_matched/result.json').read_text())
            self.assertEqual(b['config']['yolo_checkpoint'],'last')
            self.assertFalse(b['config']['yolo_val_during_training'])
            for aa,bb in zip(a['records'],b['records']):
                self.assertEqual(aa['support_ids'],bb['support_ids'])
                self.assertEqual(aa['query_ids'],bb['query_ids'])


if __name__=='__main__':unittest.main()
