"""Frozen five-support-trial BCCD held-out test on .23, sequential GPU jobs."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bloodcells.data import read_manifest
from scripts.run_smoke import save_json,audit
OUT=ROOT/'runs/detection23'


def prepare():
    audit(OUT)
    with (ROOT/'data/manifests/bccd_boxes.csv').open() as stream:
        boxes={}
        for r in csv.DictReader(stream):boxes.setdefault(r['sample_id'],[]).append([float(r[k]) for k in ['xmin','ymin','xmax','ymax']])
    for split in ['train','val','test']:
        destination=ROOT/f'data/processed/bccd/labels/{split}';destination.mkdir(parents=True,exist_ok=True)
        for r in read_manifest(f'data/splits/bccd_{split}.csv'):
            width,height=int(r['width']),int(r['height']);lines=[]
            for x1,y1,x2,y2 in boxes.get(r['sample_id'],[]):
                assert 0<=x1<x2<=width and 0<=y1<y2<=height
                lines.append(f'0 {(x1+x2)/2/width:.10f} {(y1+y2)/2/height:.10f} {(x2-x1)/width:.10f} {(y2-y1)/height:.10f}')
            (destination/(Path(r['path']).stem+'.txt')).write_text('\n'.join(lines)+'\n')
    sources=['configs/detection23.json','scripts/run_detection23.py','scripts/run_matched_yolo.py','scripts/run_devit_smoke.py','scripts/evaluate_devit_smoke.py','data/splits/bccd_train.csv','data/splits/bccd_val.csv','data/splits/bccd_test.csv','data/manifests/bccd_boxes.csv','data/episodes/detection.jsonl','models/yolo11n.pt','models/devit/vits_0089999.pth','models/devit/background_prototypes.vits14.pth','models/devit/fs_coco14_base_train.vits14.pkl','models/devit/fs_coco_trainval_novel_10shot.vits14.pkl']
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
    lock=OUT/'protocol.lock.json'
    if lock.exists():
        if json.loads(lock.read_text())['sha256']!=hashes:raise ValueError('Frozen detection protocol changed')
    else:save_json(lock,{'sha256':hashes,'test_tuning':False,'note':'Locked before first BCCD test model inference; no target checkpoint selection by test.'})


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    c=json.loads((ROOT/'configs/detection23.json').read_text());state={'status':'running','completed':[],'demo_migration':False}
    save_json(OUT/'status.json',state)
    try:
        prepare()
        for trial in c['trials']:
            config={**c,'trial':trial,'output':f'runs/detection23/trial{trial}/devit','yolo_output':f'runs/detection23/trial{trial}/yolo_matched'}
            path=OUT/f'trial{trial}.json';save_json(path,config)
            for method,py,script in [('yolo_matched','.venv23/bin/python','scripts/run_matched_yolo.py'),('devit','.venv-devit23/bin/python','scripts/run_devit_smoke.py')]:
                folder=OUT/f'trial{trial}/{method}';result=folder/'result.json'
                done=result.exists() and json.loads(result.read_text()).get('status')=='passed'
                if not done:
                    subprocess.run([sys.executable,'scripts/monitor_remote_job.py','--output',str(folder/'memory_process.json'),'--',py,script,'--config',str(path)],cwd=ROOT,check=True)
                subprocess.run(['.venv-devit23/bin/python','scripts/evaluate_devit_smoke.py','--directory',str(folder)],cwd=ROOT,check=True)
                state['completed'].append({'trial':trial,'method':method});save_json(OUT/'status.json',state)
        subprocess.run([sys.executable,'scripts/report_detection23.py'],cwd=ROOT,check=True)
        state['status']='passed'
    except Exception as e:state.update(status='failed',error=str(e));raise
    finally:save_json(OUT/'status.json',state)


if __name__=='__main__':main()
