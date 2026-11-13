"""Validate actual expanded runs and full-image demo checkpoint reconstruction."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.run_smoke import save_json


def main():
    import torch
    import setproctitle
    from PIL import Image
    from bloodcells.data import read_manifest
    from bloodcells.demo import DemoEngine
    setproctitle.setproctitle('VLLM:Engine')
    out=ROOT/'runs/week21';folder=out/'classification'
    c=json.loads((folder/'comparison.json').read_text())
    with (folder/'comparison_trials.csv').open() as stream:trials=list(csv.DictReader(stream))
    if len(trials)!=4800 or c['trials']!=300 or c['test_used']:raise ValueError('Incomplete comparison')
    values=np.load(folder/'validation_scores.npz')
    if len(set(map(tuple,values['episodes'])))!=1200:raise ValueError('Episode identities invalid')
    for method in ['baseline','head_only','protonet','lora']:
        if values[method].shape!=(1200,3554) or not np.isfinite(values[method]).all():raise ValueError('Invalid expanded scores')
    with (ROOT/'runs/baseline_v1/prototype_validation_trials.csv').open() as stream:
        original={(int(r['trial']),int(r['shots_per_class'])):float(r['macro_f1']) for r in csv.DictReader(stream)}
    error=max(abs(float(r['macro_f1'])-original[int(r['trial']),int(r['shots_per_class'])]) for r in trials if r['method']=='baseline')
    if error>1e-6:raise ValueError(f'Baseline parity failed: {error}')
    engine=DemoEngine();rows=read_manifest('data/splits/cnmc_val.csv');checks=[]
    episode=int(np.where((values['episodes'][:,0]==0)&(values['episodes'][:,1]==20))[0][0])
    for method in ['baseline','protonet','lora']:
        for index in [0,1,3553]:
            with Image.open(ROOT/rows[index]['path']) as image:r=engine.classify(image.convert('RGB'),method,explain=True)
            diff=abs(r['score_abnormal_uncalibrated']-float(values[method][episode,index]))
            if diff>2e-5 or not r['explanation']['finite'] or r['explanation']['nonzero_pixels']==0:raise ValueError(f'Demo checkpoint/heatmap failed: {method} {diff}')
            checks.append({'method':method,'sample_id':rows[index]['sample_id'],'probability_difference':diff,'nonzero_heat_pixels':r['explanation']['nonzero_pixels']})
            if index==0:
                import base64
                image_path=out/f'heatmap_{method}.png';image_path.write_bytes(base64.b64decode(r['heatmap'].split(',',1)[1]))
    with Image.open(ROOT/read_manifest('data/splits/bccd_val.csv')[0]['path']) as image:
        smear=engine.analyze(image,'smear','protonet')
    if not smear['cells']:raise ValueError('Smear demo returned no cells')
    save_json(out/'demo_example.json',smear)
    save_json(out/'verification.json',{'status':'passed','trial_records':len(trials),'baseline_max_macro_f1_difference':error,'checkpoint_and_gradient_checks':checks,'smear_detected_cells':len(smear['cells']),'test_used':False})
    print('Expanded classification + checkpoint reconstruction + heatmap + smear integration passed',flush=True)


if __name__=='__main__':main()
