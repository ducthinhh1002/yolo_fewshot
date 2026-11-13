"""Increase labeled data/training budget on validation; separate full and few-shot."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bloodcells.data import read_manifest
from scripts.run_smoke import save_json,gpu_budget,gpu_stats
OUT=ROOT/'runs/improve23'


def config():return json.loads((ROOT/'configs/improve23.json').read_text())


def support(case):
    train=read_manifest('data/splits/bccd_train.csv')
    if case=='full205':return train
    trial=int(case.replace('few20_trial',''))
    episodes=[json.loads(s) for s in (ROOT/'data/episodes/detection.jsonl').read_text().splitlines()]
    episode=next(e for e in episodes if e['trial']==trial and e['shots_per_class']==20)
    lookup={r['sample_id']:r for r in train}
    return [lookup[s] for s in episode['support_ids']]


def yaml_for(case):
    folder=OUT/case/'dataset'
    for split,rows in [('train',support(case)),('val',read_manifest('data/splits/bccd_val.csv'))]:
        for r in rows:
            source=ROOT/r['path']
            for kind,path in [('images',source),('labels',ROOT/f'data/processed/bccd/labels/{split}/{source.stem}.txt')]:
                target=folder/kind/split/path.name;target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():target.symlink_to(path)
    yaml=folder/'dataset.yaml';yaml.write_text(f'path: {folder}\ntrain: images/train\nval: images/val\nnames:\n  0: WBC\n')
    return yaml


def predict(model,case,split,destination,c):
    rows=read_manifest(f'data/splits/bccd_{split}.csv');results=[]
    for row in rows:
        p=model.predict(str(ROOT/row['path']),imgsz=c['imgsz'],conf=c['score_floor'],max_det=c['max_det'],device=0,verbose=False)[0]
        results.append({'sample_id':row['sample_id'],'boxes_xyxy':p.boxes.xyxy.cpu().tolist(),'scores':p.boxes.conf.cpu().tolist()})
    ids=[r['sample_id'] for r in support(case)]
    with (ROOT/'data/manifests/bccd_boxes.csv').open() as stream:box_count=sum(r['sample_id'] in ids for r in csv.DictReader(stream))
    save_json(destination/'result.json',{'status':'passed','config':{'query_split':f'bccd_{split}','query_images':None},'records':[{'shots_per_class':len(ids),'support_ids':ids,'annotated_wbc_boxes':box_count,'query_ids':[r['sample_id'] for r in rows],'results':results}],'test_used':split=='test','memory':gpu_stats()})


def worker(action,case):
    import torch,setproctitle
    from ultralytics import YOLO
    c=config();gpu_budget(c);setproctitle.setproctitle(c['process_name']);torch.manual_seed(c['seed'])
    folder=OUT/case;folder.mkdir(parents=True,exist_ok=True)
    if action=='reference':
        trial=int(case.replace('few20_trial',''))
        path=ROOT/f'runs/detection23/trial{trial}/yolo_matched/20shot/fit/weights/last.pt'
        predict(YOLO(str(path)),case,'val',folder/'reference15_val',c)
        return
    if action=='fit':
        model=YOLO(str(ROOT/c['model']))
        model.train(data=str(yaml_for(case)),epochs=c['epochs'],patience=c['patience'],imgsz=c['imgsz'],batch=c['full_batch'] if case=='full205' else c['few_batch'],workers=2,device=0,seed=c['seed'],amp=False,plots=False,project=str(folder),name='fit',exist_ok=True,verbose=False,val=True,max_det=c['max_det'])
        best=Path(model.trainer.best)
        with (folder/'fit/results.csv').open() as stream:history=list(csv.DictReader(stream))
        info={'case':case,'train_images':len(support(case)),'max_epochs':c['epochs'],'epochs_completed':len(history),'checkpoint':str(best),'checkpoint_sha256':hashlib.sha256(best.read_bytes()).hexdigest(),'selection':'best_validation_fitness_only','test_used_for_selection':False,'memory':gpu_stats()}
        predict(YOLO(str(best)),case,'val',folder/'val',c)
        save_json(folder/'fit.json',info)
        print('Training complete',case,len(history),'epochs',flush=True)
    elif action=='test':
        info=json.loads((folder/'fit.json').read_text());checkpoint=Path(info['checkpoint'])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=info['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
        predict(YOLO(str(checkpoint)),case,'test',folder/'test',c)


def main():
    c=config();OUT.mkdir(parents=True,exist_ok=True);cases=['full205']+[f'few20_trial{t}' for t in c['trials']]
    sources=['configs/improve23.json','scripts/run_improve23.py','data/splits/bccd_train.csv','data/splits/bccd_val.csv','data/episodes/detection.jsonl','models/yolo11n.pt']
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources};lock=OUT/'development.lock.json'
    if lock.exists():
        if json.loads(lock.read_text())!=hashes:raise ValueError('Development configuration changed; use a new run')
    else:save_json(lock,hashes)
    state={'status':'running','completed':[],'test_scope':'exploratory_followup_previously_inspected_test'};save_json(OUT/'status.json',state)
    try:
        def execute(action,case):
            subprocess.run([sys.executable,'scripts/monitor_remote_job.py','--output',str(OUT/case/f'{action}_memory.json'),'--',sys.executable,'scripts/run_improve23.py','--action',action,'--case',case],cwd=ROOT,check=True)
        def evaluate(path):subprocess.run(['.venv-devit23/bin/python','scripts/evaluate_devit_smoke.py','--directory',str(path)],cwd=ROOT,check=True)
        for case in cases:
            if case!='full205':
                if not (OUT/case/'reference15_val/result.json').exists():execute('reference',case)
                evaluate(OUT/case/'reference15_val')
            if not (OUT/case/'fit.json').exists():execute('fit',case)
            evaluate(OUT/case/'val')
            state['completed'].append(case);save_json(OUT/'status.json',state)
        selection={case:json.loads((OUT/case/'fit.json').read_text()) for case in cases}
        selected=OUT/'selection.lock.json'
        if selected.exists():
            if json.loads(selected.read_text())!=selection:raise ValueError('Validation-selected checkpoints changed after test access')
        else:save_json(selected,selection)
        for case in cases:
            if not (OUT/case/'test/result.json').exists():execute('test',case)
            evaluate(OUT/case/'test')
        subprocess.run([sys.executable,'scripts/report_improve23.py'],cwd=ROOT,check=True)
        state['status']='passed'
    except Exception as e:state.update(status='failed',error=str(e));raise
    finally:save_json(OUT/'status.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=['fit','reference','test']);p.add_argument('--case');args=p.parse_args()
    worker(args.action,args.case) if args.action else main()
