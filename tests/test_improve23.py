import hashlib
import json
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/improve23'


@unittest.skipUnless((ROOT/'output/reports/improve23_server.json').exists() and (OUT/'selection.lock.json').exists(),
                     'runs/improve23 not present (raw run outputs are not published)')
class ImprovementArtifacts(unittest.TestCase):
    def test_budgets_and_train_val_test_disjoint(self):
        import csv
        ids={split:{r['sample_id'] for r in csv.DictReader((ROOT/f'data/splits/bccd_{split}.csv').open())} for split in ['train','val','test']}
        self.assertFalse(ids['train']&ids['val']);self.assertFalse(ids['train']&ids['test'])
        self.assertEqual(len(ids['train']),205)
        for case in ['full205']+[f'few20_trial{t}' for t in range(5)]:
            for split in ['val','test']:
                r=json.loads((OUT/case/split/'result.json').read_text(encoding='utf-8'))['records'][0]
                self.assertEqual(set(r['query_ids']),ids[split]);self.assertTrue(set(r['support_ids'])<=ids['train'])
                self.assertEqual(len(r['support_ids']),205 if case=='full205' else 20)
                self.assertEqual(r['annotated_wbc_boxes'],214 if case=='full205' else 20)
            if case!='full205':
                a=json.loads((OUT/case/'reference15_val/result.json').read_text(encoding='utf-8'))['records'][0]
                self.assertEqual(a['support_ids'],r['support_ids'])
                trial=int(case.replace('few20_trial',''))
                previous=json.loads((ROOT/f'runs/detection23/trial{trial}/yolo_matched/result.json').read_text(encoding='utf-8'))
                old=next(v for v in previous['records'] if v['shots_per_class']==20)
                self.assertEqual(old['support_ids'],r['support_ids'])

    def test_checkpoint_selection_epochs_and_memory(self):
        selected=json.loads((OUT/'selection.lock.json').read_text(encoding='utf-8'))
        for info in selected.values():
            self.assertFalse(info['test_used_for_selection']);self.assertGreater(info['epochs_completed'],15)
            self.assertLessEqual(info['epochs_completed'],100)
            self.assertEqual(hashlib.sha256(Path(info['checkpoint']).read_bytes()).hexdigest(),info['checkpoint_sha256'])
        report=json.loads((ROOT/'output/reports/improve23_server.json').read_text(encoding='utf-8'))
        self.assertFalse(report['test_used_for_selection']);self.assertIn('previously_inspected',report['test_scope'])
        for m in report['memory']:
            self.assertEqual(m['returncode'],0);self.assertFalse(m['limit_breached']);self.assertGreater(m['samples'],0)
            self.assertLess(m['peak_process_memory_mib']*1024**2,20_000_000_000)


if __name__=='__main__':unittest.main()
