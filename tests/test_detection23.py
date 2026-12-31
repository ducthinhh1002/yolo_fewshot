import hashlib
import json
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/detection23'


@unittest.skipUnless((ROOT/'output/reports/detection23_server.json').exists(),'Detection23 outputs absent')
class Detection23Artifacts(unittest.TestCase):
    def test_frozen_protocol_and_exact_budgets(self):
        if not (OUT/'trial0/devit/result.json').exists():self.skipTest('runs/detection23 not present (raw run outputs are not published)')
        report=json.loads((ROOT/'output/reports/detection23_server.json').read_text(encoding='utf-8'))
        self.assertTrue(report['test_used']);self.assertFalse(report['test_tuning']);self.assertFalse(report['demo_migration'])
        self.assertEqual(report['images'],72);self.assertEqual(report['wbc_boxes'],71)
        self.assertEqual(len(report['per_trial']),40);self.assertEqual(len(report['summary']),8)
        for path,h in report['protocol']['sha256'].items():self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),h)
        for trial in range(5):
            a=json.loads((OUT/f'trial{trial}/devit/result.json').read_text(encoding='utf-8'))
            b=json.loads((OUT/f'trial{trial}/yolo_matched/result.json').read_text(encoding='utf-8'))
            self.assertEqual(a['missing_learned_parameters'],[])
            for aa,bb in zip(a['records'],b['records']):
                self.assertEqual(aa['support_ids'],bb['support_ids']);self.assertEqual(aa['query_ids'],bb['query_ids'])
                self.assertEqual(len(aa['support_ids']),aa['shots_per_class'])
                self.assertFalse(set(aa['support_ids'])&set(aa['query_ids']))
                self.assertEqual(bb['checkpoint_policy'],'last')

    def test_memory_and_metric_bounds(self):
        report=json.loads((ROOT/'output/reports/detection23_server.json').read_text(encoding='utf-8'))
        for r in report['per_trial']:
            self.assertTrue(0<=r['ap50']<=1);self.assertTrue(0<=r['ap_50_95']<=1)
            self.assertEqual(r['tp_conf025_iou05']+r['fn_conf025_iou05'],71)
        for m in report['memory']:
            self.assertEqual(m['returncode'],0);self.assertFalse(m['limit_breached'])
            self.assertGreater(m['samples'],0);self.assertLess(m['peak_process_memory_mib']*1024**2,20_000_000_000)


if __name__=='__main__':unittest.main()
