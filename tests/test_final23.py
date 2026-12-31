import json
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT/'output/reports/final23_server.json').exists(),'Final23 outputs not present')
class FinalEvaluationArtifacts(unittest.TestCase):
    def test_all_methods_datasets_trials_and_shots(self):
        report=json.loads((ROOT/'output/reports/final23_server.json').read_text(encoding='utf-8'))
        self.assertTrue(report['test_used']);self.assertFalse(report['test_tuning'])
        self.assertEqual(report['threshold'],.5)
        self.assertEqual(len(report['per_trial']),9600);self.assertEqual(len(report['summary']),32)
        keys={(r['dataset'],r['method'],r['trial'],r['shots_per_class']) for r in report['per_trial']}
        self.assertEqual(len(keys),9600)
        for r in report['summary']:
            self.assertEqual(r['support_trials'],300)
            self.assertEqual(r['images'],3548 if r['dataset']=='cnmc' else 7205)
            for metric in ['macro_f1','sensitivity','specificity','auroc','auprc']:
                self.assertTrue(np.isfinite(r[metric]['mean']));self.assertTrue(0<=r[metric]['mean']<=1)

    def test_patient_ci_and_cache_parity(self):
        if not (ROOT/'runs/final23/cache/cache.json').exists():self.skipTest('runs/final23 not present (raw run outputs are not published)')
        report=json.loads((ROOT/'output/reports/final23_server.json').read_text(encoding='utf-8'))
        self.assertEqual(len(report['patient_bootstrap_trial0']),16)
        for r in report['patient_bootstrap_trial0']:
            self.assertTrue(0<=r['low95']<=r['high95']<=1)
        cache=json.loads((ROOT/'runs/final23/cache/cache.json').read_text(encoding='utf-8'))
        for r in cache.values():self.assertLess(r['parity_max_abs'],1e-5)

    def test_frozen_protocol_integrity_and_memory(self):
        if not (ROOT/'runs/final23/protocol.lock.json').exists():self.skipTest('runs/final23 not present (raw run outputs are not published)')
        from scripts.run_final23 import digest
        directory=ROOT/'runs/final23'
        lock=json.loads((directory/'protocol.lock.json').read_text(encoding='utf-8'))
        for path,h in lock['sha256'].items():self.assertEqual(digest(ROOT/path),h)
        self.assertEqual(lock['gpu_visible'],'1')
        for stage in ['cache_process','adaptation_process']:
            m=json.loads((directory/f'{stage}_memory.json').read_text(encoding='utf-8'))
            self.assertEqual(m['returncode'],0);self.assertFalse(m['limit_breached'])
            self.assertGreater(m['samples'],0)
            self.assertLess(m['peak_process_memory_mib']*1024**2,20_000_000_000)


if __name__=='__main__':unittest.main()
