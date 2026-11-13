"""Four annotation-matched YOLO trials, independent pretrained initialization."""
from pathlib import Path
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_smoke import gpu_budget,gpu_stats,save_json
from bloodcells.data import read_manifest


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/week21_detection.json');args=parser.parse_args()
    import torch
    import setproctitle
    from ultralytics import YOLO
    c=json.loads((ROOT/args.config).read_text())
    setproctitle.setproctitle(c['process_name']);gpu_budget(c)
    out=ROOT/c.get('yolo_output','runs/week21/yolo_matched');out.mkdir(parents=True,exist_ok=True)
    with (ROOT/'data/episodes/detection.jsonl').open() as stream:
        episodes=[json.loads(line) for line in stream if json.loads(line)['trial']==c['trial']]
    train={r['sample_id']:r for r in read_manifest('data/splits/bccd_train.csv')}
    val=read_manifest('data/splits/bccd_val.csv')
    query=read_manifest(f'data/splits/{c.get("query_split","bccd_val")}.csv')
    records=[]
    for e in episodes:
        k=e['shots_per_class']
        if k not in c['shots']: continue
        folder=out/f'{k}shot'
        for split,rows in [('train',[train[s] for s in e['support_ids']]),('val',val)]:
            (folder/'images'/split).mkdir(parents=True,exist_ok=True)
            (folder/'labels'/split).mkdir(parents=True,exist_ok=True)
            for row in rows:
                source=ROOT/row['path']
                shutil.copy2(source,folder/'images'/split/source.name)
                shutil.copy2(ROOT/'data/processed/bccd/labels'/split/(source.stem+'.txt'),folder/'labels'/split/(source.stem+'.txt'))
        yaml=folder/'dataset.yaml'
        yaml.write_text(f'path: {folder.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: WBC\n')
        model=YOLO(str(ROOT/'models/yolo11n.pt'))
        model.train(data=str(yaml),epochs=c['yolo_epochs'],patience=0,imgsz=c['yolo_image_size'],batch=c['yolo_batch'],workers=0,device=0,seed=c['seed'],amp=False,plots=False,project=str(folder),name='fit',exist_ok=True,verbose=False,val=c.get('yolo_val_during_training',True))
        checkpoint=Path(model.trainer.last if c.get('yolo_checkpoint')=='last' else model.trainer.best)
        model=YOLO(str(checkpoint))
        results=[]
        for row in query:
            p=model.predict(str(ROOT/row['path']),imgsz=c['yolo_image_size'],conf=c['score_threshold'],max_det=c['detections_per_image'],device=0,verbose=False)[0]
            results.append({'sample_id':row['sample_id'],'boxes_xyxy':p.boxes.xyxy.cpu().tolist(),'scores':p.boxes.conf.cpu().tolist()})
        records.append({'shots_per_class':k,'support_ids':e['support_ids'],'annotated_wbc_boxes':k,'query_ids':[r['sample_id'] for r in query],'results':results,'best_checkpoint':str(checkpoint),'checkpoint_policy':c.get('yolo_checkpoint','best')})
        save_json(out/'result.json',{'status':'passed' if len(records)==len(c['shots']) else 'running','config':c,'records':records,'memory':gpu_stats(),'test_used':c.get('query_split','bccd_val')=='bccd_test','note':'Same target support/query; external pretraining and architecture differ. One support trial per artifact.'})
        del model;torch.cuda.empty_cache()
        print(f'Matched YOLO {k}-shot completed',flush=True)


if __name__=='__main__':main()
