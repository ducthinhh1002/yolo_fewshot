import json
from pathlib import Path
import tempfile
import unittest
import torch
from bloodcells.ssl import CenteredLoss,ema_update,patch_mask,koleo,UnlabeledCrops
ROOT=Path(__file__).resolve().parents[1]


class SSLMechanics(unittest.TestCase):
    def test_distillation_detaches_teacher_and_has_student_gradient(self):
        objective=CenteredLoss(3)
        s=torch.tensor([[1.,0.,-1.]],requires_grad=True);t=torch.tensor([[2.,0.,-2.]],requires_grad=True)
        loss=objective(s,objective.targets(t,.07));loss.backward()
        self.assertIsNone(t.grad);self.assertGreater(float(s.grad.abs().sum()),0)
        objective.update(t);torch.testing.assert_close(objective.center,t.detach()*.1)

    def test_ema_mask_and_repulsion(self):
        a=torch.nn.Linear(2,2,bias=False);b=torch.nn.Linear(2,2,bias=False).requires_grad_(False)
        with torch.no_grad():a.weight.fill_(1);b.weight.zero_()
        ema_update(a,b,.75);torch.testing.assert_close(b.weight,torch.full((2,2),.25))
        m=patch_mask(4,256,.4,'cpu');self.assertTrue((m.sum(1)==102).all())
        z=torch.eye(4,requires_grad=True);loss=koleo(z);loss.backward();self.assertTrue(torch.isfinite(z.grad).all())

    def test_dataset_has_images_only_and_rejects_labels(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary);Image.new('RGB',(32,32),'purple').save(p/'cell.png')
            manifest=p/'rows.json';row={'sample_id':'cell','path':'cell.png','sha256':'fixture'}
            manifest.write_text(json.dumps([row]));item=UnlabeledCrops(manifest,p)[0]
            self.assertEqual(set(item),{'global','local','sample_id'})
            self.assertEqual(tuple(item['global'].shape),(2,3,224,224));self.assertEqual(tuple(item['local'].shape),(4,3,98,98))
            row['label']=1;manifest.write_text(json.dumps([row]))
            with self.assertRaises(ValueError):UnlabeledCrops(manifest,p)


@unittest.skipUnless((ROOT/'runs/ssl23/training_summary.json').exists(),'SSL run not complete')
class SSLArtifacts(unittest.TestCase):
    def test_unlabeled_budget_full_backbone_and_coverage(self):
        p=ROOT/'runs/ssl23';summary=json.loads((p/'training_summary.json').read_text(encoding='utf-8'))
        self.assertFalse(summary['labels_used_for_ssl']);self.assertFalse(summary['test_or_external_used'])
        self.assertEqual(summary['unique_unlabeled_images'],3455);self.assertEqual(summary['epochs'],10)
        self.assertGreater(summary['student_trainable_parameters'],20_000_000)
        self.assertGreater(summary['sampled_backbone_parameter_change_max_abs'],0)
        self.assertFalse(summary['teacher_parameters_require_grad'])
        for row in json.loads((p/'unlabeled_train.json').read_text(encoding='utf-8')):self.assertEqual(set(row),{'sample_id','path','sha256'})
        import csv
        with (ROOT/'data/splits/cnmc_train.csv').open() as stream:expected={r['sample_id'] for r in csv.DictReader(stream)}
        self.assertEqual({r['sample_id'] for r in json.loads((p/'unlabeled_train.json').read_text(encoding='utf-8'))},expected)
        for r in summary['history']:
            self.assertEqual(r['unique_images'],3455);self.assertGreater(r['feature_std'],.001)

    def test_memory_and_checkpoint_loading_contract(self):
        p=ROOT/'runs/ssl23'
        for stage in ['smoke','train']:
            m=json.loads((p/f'{stage}_memory.json').read_text(encoding='utf-8'));self.assertEqual(m['returncode'],0)
            self.assertFalse(m['limit_breached']);self.assertGreater(m['samples'],0)
            self.assertLess(m['peak_process_memory_mib']*1024**2,20_000_000_000)
        for epoch in [5,10]:
            self.assertTrue((p/f'teacher_epoch{epoch}/config.json').exists());self.assertTrue((p/f'teacher_epoch{epoch}/model.safetensors').exists())

    def test_validation_only_paired_episodes_and_exported_teacher_changes(self):
        import numpy as np
        import csv
        p=ROOT/'runs/ssl23';r=json.loads((p/'validation.json').read_text(encoding='utf-8'))
        self.assertFalse(r['test_used']);self.assertFalse(r['external_used']);self.assertFalse(r['labels_used_for_ssl'])
        self.assertEqual(len(r['summary']),12)
        for row in r['summary']:self.assertEqual(row['trials'],300)
        with (ROOT/'data/splits/cnmc_val.csv').open() as stream:expected=[row['sample_id'] for row in csv.DictReader(stream)]
        for name in ['original','ssl_epoch5','ssl_epoch10']:
            z=np.load(p/f'evaluation/{name}/validation_scores.npz')
            self.assertEqual(z['scores'].shape,(1200,3554));self.assertEqual(z['sample_ids'].tolist(),expected)
            self.assertTrue(np.isfinite(z['scores']).all());self.assertEqual(len(set(map(tuple,z['episodes']))),1200)
            if name!='original':self.assertGreater(r['diagnostics'][name]['sampled_parameter_delta_max_abs'],0)


if __name__=='__main__':unittest.main()
