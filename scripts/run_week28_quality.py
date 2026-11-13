"""Development-only patient-disjoint calibration and color ablations. Never opens test."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bloodcells.data import read_manifest
from scripts.run_smoke import save_json
OUT=ROOT/'runs/week28'


def f1(y,p,threshold=.5):
    pred=np.asarray(p)>=threshold; y=np.asarray(y)
    tp=((y==1)&pred).sum(axis=-1);tn=((y==0)&~pred).sum(axis=-1)
    err=(pred!=y).sum(axis=-1)
    return .5*(2*tp/np.maximum(2*tp+err,1)+2*tn/np.maximum(2*tn+err,1))


def partitions(rows):
    patients={}
    for r in rows:
        pid=r['patient_id'];label=int(r['label'])
        if not pid: raise ValueError('Patient ID required')
        if pid in patients and patients[pid]!=label: raise ValueError('Mixed patient labels')
        patients[pid]=label
    fit=[];evaluation=[]
    for label in [0,1]:
        ordered=sorted([p for p,v in patients.items() if v==label],key=lambda p:hashlib.sha256(('week28:'+p).encode()).hexdigest())
        if len(ordered)<2: raise ValueError('Need two patients per class')
        fit.extend(ordered[::2]);evaluation.extend(ordered[1::2])
    assert not set(fit)&set(evaluation)
    return np.array([r['patient_id'] in fit for r in rows]),{'selection_patients':fit,'evaluation_patients':evaluation}


def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-60,60)))


def calibration():
    data=np.load(ROOT/'runs/week21/classification/validation_scores.npz')
    rows=read_manifest('data/splits/cnmc_val.csv')
    assert [r['sample_id'] for r in rows]==data['sample_ids'].tolist()
    fit,split=partitions(rows);y=data['labels'];episodes=data['episodes']
    save_json(OUT/'development_partition.json',{**split,'selection_sample_ids':data['sample_ids'][fit].tolist(),'evaluation_sample_ids':data['sample_ids'][~fit].tolist(),'selection_trials':list(range(50)),'evaluation_trials':list(range(50,300)),'note':'Both partitions derive from previously inspected validation; not an untouched final test.'})
    result=[]
    for method in ['baseline','head_only','protonet','lora']:
        for k in [1,5,10,20]:
            a=data[method][(episodes[:,1]==k)&(episodes[:,0]<50)][:,fit].astype(float)
            b=data[method][(episodes[:,1]==k)&(episodes[:,0]>=50)][:,~fit].astype(float)
            la=np.log(np.clip(a,1e-7,1-1e-7)/np.clip(1-a,1e-7,1));lb=np.log(np.clip(b,1e-7,1-1e-7)/np.clip(1-b,1e-7,1))
            temperatures=np.geomspace(.05,20,81)
            losses=[float(np.mean(np.logaddexp(0,la/t)-y[fit]*la/t)) for t in temperatures]
            temperature=float(temperatures[np.argmin(losses)])
            ca=sigmoid(la/temperature);cb=sigmoid(lb/temperature)
            thresholds=np.linspace(.05,.95,181)
            scores=[float(f1(y[fit],ca,t).mean()) for t in thresholds]
            # Prefer the threshold closest to .5 on ties.
            best=max(range(len(scores)),key=lambda i:(scores[i],-abs(thresholds[i]-.5)))
            threshold=float(thresholds[best])
            record={'method':method,'shots_per_class':k,'temperature':temperature,'threshold':threshold,'selection_trials':len(a),'evaluation_trials':len(b)}
            for name,p,t in [('raw',b,.5),('temperature_only',cb,.5),('selected_threshold',cb,threshold)]:
                vector=f1(y[~fit],p,t)
                pp=np.clip(p,1e-7,1-1e-7)
                record[name]={'macro_f1_mean':float(vector.mean()),'macro_f1_sd':float(vector.std(ddof=1)),'brier':float(((p-y[~fit])**2).mean()),'nll':float((-y[~fit]*np.log(pp)-(1-y[~fit])*np.log(1-pp)).mean())}
            result.append(record)
    save_json(OUT/'calibration.json',{'records':result,'test_used':False,'selection':'First 50 support trials and selection patients only','evaluation':'Other 250 support trials and disjoint validation patients','limitation':'Development resplit of previously inspected validation. No final generalization claim; cells/trials not independent patients.'})
    print('Patient-disjoint development calibration complete',flush=True)


def color_image(image,mode):
    from PIL import Image,ImageOps
    if mode=='grayscale':return ImageOps.grayscale(image).convert('RGB')
    a=np.asarray(image.convert('RGB'),dtype=np.float32);mask=a.max(-1)>15
    if mask.any():
        means=a[mask].mean(0);scale=np.clip(means.mean()/np.maximum(means,1),.5,2)
        a[mask]*=scale
    return Image.fromarray(np.clip(a,0,255).astype('uint8'))


def color():
    import torch,setproctitle
    from PIL import Image
    from torch.nn import functional as F
    from bloodcells.data import classification_tensor
    from scripts.run_adaptation import load_model
    from scripts.run_smoke import gpu_budget,gpu_stats
    c=json.loads((ROOT/'configs/week21_classification.json').read_text())
    setproctitle.setproctitle('VLLM:Engine');gpu_budget(c)
    processor,model=load_model(c)
    train=read_manifest('data/splits/cnmc_train.csv');val=read_manifest('data/splits/cnmc_val.csv')
    fit,split=partitions(val);labels=np.array([int(r['label']) for r in val])
    episodes=[json.loads(s) for s in (ROOT/'data/episodes/classification.jsonl').read_text().splitlines()]
    index={r['sample_id']:i for i,r in enumerate(train)}
    results=[]
    for mode in ['original','grayscale','gray_world_foreground']:
        features={}
        for name,rows in [('train',train),('val',val)]:
            if mode=='original':
                cached=np.load(ROOT/f'runs/baseline_v1/cnmc_{name}_features.npz')
                assert cached['sample_ids'].tolist()==[r['sample_id'] for r in rows]
                features[name]=cached['features'];continue
            path=OUT/f'{mode}_{name}_features.npz'
            if path.exists():
                z=np.load(path);assert z['sample_ids'].tolist()==[r['sample_id'] for r in rows]
                features[name]=z['features'];continue
            chunks=[]
            with torch.inference_mode():
                for start in range(0,len(rows),16):
                    batch=[]
                    for r in rows[start:start+16]:
                        with Image.open(ROOT/r['path']) as image:
                            image=color_image(image.convert('RGB'),mode)
                            batch.append(classification_tensor(image,mean=processor.image_mean,std=processor.image_std))
                    f=model(pixel_values=torch.stack(batch).cuda()).last_hidden_state[:,0,:]
                    chunks.append(F.normalize(f.float(),dim=-1).cpu().numpy())
            features[name]=np.concatenate(chunks)
            np.savez_compressed(path,features=features[name],sample_ids=np.array([r['sample_id'] for r in rows]))
        for k in [1,5,10,20]:
            groups={'selection':[],'evaluation':[]}
            for e in episodes:
                if e['shots_per_class']!=k:continue
                s=features['train'][[index[x] for x in e['support_ids']]]
                centers=np.stack([s[:k].mean(0),s[k:].mean(0)]);centers/=np.linalg.norm(centers,axis=1,keepdims=True)
                pred=features['val']@centers.T
                prob=sigmoid(pred[:,1]-pred[:,0])
                phase='selection' if e['trial']<50 else 'evaluation';mask=fit if phase=='selection' else ~fit
                groups[phase].append(float(f1(labels[mask],prob[mask])))
            results.append({'mode':mode,'shots_per_class':k,**{phase:{'mean':float(np.mean(v)),'sd':float(np.std(v,ddof=1)),'trials':len(v)} for phase,v in groups.items()}})
        print('Color ablation complete: '+mode,flush=True)
    selected={str(k):max([r for r in results if r['shots_per_class']==k],key=lambda r:r['selection']['mean'])['mode'] for k in [1,5,10,20]}
    save_json(OUT/'color.json',{'records':results,'selected_mode_per_shot':selected,'memory':gpu_stats(),'test_used':False,'scope':'Frozen DINOv2 cosine prototype only. Deterministic per-image transforms; no stain-reference fitting or claim of clinical stain normalization. Selection first50 trials/selection patients; evaluation other250/disjoint patients.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['calibration','color'],required=True);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    calibration() if args.stage=='calibration' else color()
