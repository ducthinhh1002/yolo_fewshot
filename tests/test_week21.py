import csv
import json
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/week21'


@unittest.skipUnless((OUT/'verification.json').exists(),'Expanded week21 outputs not present')
class Week21Artifacts(unittest.TestCase):
    def test_300_trials_and_model_demo_parity(self):
        v=json.loads((OUT/'verification.json').read_text(encoding='utf-8'))
        self.assertEqual(v['status'],'passed');self.assertEqual(v['trial_records'],4800)
        self.assertLess(v['baseline_max_macro_f1_difference'],1e-6)
        for r in v['checkpoint_and_gradient_checks']:
            self.assertLess(r['probability_difference'],2e-5);self.assertGreater(r['nonzero_heat_pixels'],0)
        self.assertFalse(v['test_used'])

    def test_matched_detection_annotation_budgets_and_queries(self):
        a=json.loads((OUT/'devit/result.json').read_text(encoding='utf-8'))
        b=json.loads((OUT/'yolo_matched/result.json').read_text(encoding='utf-8'))
        with (ROOT/'data/splits/bccd_val.csv').open() as stream:val=[r['sample_id'] for r in csv.DictReader(stream)]
        self.assertEqual(len(val),87)
        for d in [a,b]:
            self.assertEqual(d['status'],'passed');self.assertFalse(d['test_used'])
            self.assertLess(d['memory']['peak_reserved_gib'],16)
        for aa,bb in zip(a['records'],b['records']):
            self.assertEqual(aa['support_ids'],bb['support_ids'])
            k=aa['shots_per_class'];self.assertEqual(len(set(aa['support_ids'])),k)
            self.assertEqual(aa['query_ids'],val);self.assertEqual(bb['query_ids'],val)
            self.assertFalse(set(aa['support_ids'])&set(val))
            for r in aa['results']+bb['results']:
                self.assertEqual(len(r['scores']),len(r['boxes_xyxy']))
                self.assertTrue(all(np.isfinite(s) and 0<=s<=1 for s in r['scores']))

    def test_memory_monitor_and_evaluator(self):
        for name in ['devit','yolo_matched']:
            m=json.loads((OUT/name/'memory_process.json').read_text(encoding='utf-8'))
            self.assertFalse(m['limit_breached']);self.assertEqual(m['returncode'],0)
            self.assertGreater(m['samples'],0);self.assertLess(m['peak_process_memory_mib']*1024**2,20_000_000_000)
            e=json.loads((OUT/name/'evaluation.json').read_text(encoding='utf-8'))
            self.assertEqual(e['images'],87);self.assertEqual(e['ground_truth_wbc_boxes'],87)
            for r in e['results']:
                self.assertTrue(0<=r['ap50']<=1);self.assertTrue(0<=r['ap_50_95']<=1)


if __name__=='__main__':unittest.main()
