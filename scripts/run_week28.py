"""Sequential, resumable môi trường thực nghiệm development experiments; no local training."""
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_smoke import save_json
OUT=ROOT/'runs/week28'


def run(python,script,*args,memory=None):
    command=[python,script,*args]
    if memory:command=['.venv/bin/python','scripts/monitor_remote_job.py','--output',str(memory),'--',*command]
    subprocess.run(command,cwd=ROOT,check=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    state={'status':'running','test_used':False,'detection_trials':[0,1,2,3,4],'devit_trial0_source':'runs/week21','yolo_protocol':'All five trials rerun, fixed final epoch15; no checkpoint selection by validation. Partial best-validation trial1 excluded.','resource_policy':'Sequential GPU jobs, allocator cap16GiB, monitored20GB cutoff.'}
    save_json(OUT/'status.json',state)
    try:
        if not (OUT/'calibration.json').exists():run('.venv/bin/python','scripts/run_week28_quality.py','--stage','calibration')
        if not (OUT/'color.json').exists():run('.venv/bin/python','scripts/run_week28_quality.py','--stage','color',memory=OUT/'color_memory.json')
        for trial in range(5):
            c=json.loads((ROOT/'configs/week21_detection.json').read_text())
            c.update(trial=trial,output=f'runs/week28/detection/trial{trial}/devit',yolo_output=f'runs/week28/detection_final15/trial{trial}/yolo_matched',yolo_val_during_training=False,yolo_checkpoint='last')
            path=OUT/f'detection_trial{trial}.json';save_json(path,c)
            for method,py,script in [('devit','.venv-devit/bin/python','scripts/run_devit_smoke.py'),('yolo_matched','.venv/bin/python','scripts/run_matched_yolo.py')]:
                if method=='devit' and trial==0:continue
                directory=ROOT/c['output' if method=='devit' else 'yolo_output']
                result=directory/'result.json'
                complete=result.exists() and json.loads(result.read_text()).get('status')=='passed'
                if not complete:run(py,script,'--config',str(path),memory=directory/'memory_process.json')
                run('.venv-devit/bin/python','scripts/evaluate_devit_smoke.py','--directory',str(directory))
        run('.venv/bin/python','scripts/report_week28.py')
        state['status']='passed'
    except Exception as error:
        state.update(status='failed',error=str(error));raise
    finally:save_json(OUT/'status.json',state)


if __name__=='__main__':main()
