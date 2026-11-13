"""Rebuild on môi trường thực nghiệm, freeze configuration before first held-out inference."""
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_smoke import save_json
OUT=ROOT/'runs/final23'
ARCHIVES={'cnmc':'19e237f8064d502c46e0b0b3ba5c29596c336f61bee5d38dbe58192299ec2412','aml':'18a87e69b4050c8413df3df902764a65b5a9dd7c748ddc351954aa71e962ea7f','bccd':'e2ed144a0a2c6dbe351f3ddb09fb8ff2c9ad4f947bdf42b6a52dd4f38a996ba9'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def prepare():
    from bloodcells.data import read_manifest
    from scripts.run_smoke import audit
    for name,expected in ARCHIVES.items():
        path=ROOT/f'data/downloads/{name}.zip'
        if digest(path)!=expected:raise ValueError('Archive checksum mismatch: '+name)
        destination=ROOT/f'data/raw/{name}'
        if not (OUT/f'{name}_extracted.json').exists():
            destination.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(path) as archive:
                for entry in archive.infolist():
                    target=(destination/entry.filename).resolve()
                    if not target.is_relative_to(destination.resolve()):raise ValueError('Unsafe archive member')
                archive.extractall(destination)
            save_json(OUT/f'{name}_extracted.json',{'sha256':expected})
    audit(OUT)
    query=read_manifest('data/splits/cnmc_test.csv')+read_manifest('data/splits/aml_external_test.csv')
    with (OUT/'query.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(query[0]));w.writeheader();w.writerows(query)
    rows=read_manifest('data/splits/cnmc_train.csv')+read_manifest('data/splits/cnmc_val.csv')+query
    if not (OUT/'file_integrity.json').exists():
        for r in rows:
            if digest(ROOT/r['path'])!=r['sha256']:raise ValueError('Image checksum mismatch: '+r['sample_id'])
        save_json(OUT/'file_integrity.json',{'status':'passed','images':len(rows),'archives':ARCHIVES})
    sources=['configs/final23.json','scripts/run_final23.py','scripts/run_adaptation.py','bloodcells/adaptation.py','bloodcells/data.py','data/episodes/classification.jsonl','data/splits/cnmc_train.csv','data/splits/cnmc_test.csv','data/splits/aml_external_test.csv']
    locked={p:digest(ROOT/p) for p in sources}
    path=OUT/'protocol.lock.json'
    if path.exists():
        if json.loads(path.read_text())['sha256']!=locked:raise ValueError('Frozen protocol changed; do not silently retune/resume')
    else:save_json(path,{'sha256':locked,'host':socket.gethostname(),'gpu_visible':os.environ.get('CUDA_VISIBLE_DEVICES'),'packages':{p:importlib.metadata.version(p) for p in ['torch','torchvision','transformers','Pillow','numpy']},'policy':'Frozen before held-out feature extraction. No test labels in adaptation; all support from train. No cross-source target adaptation.'})
    print('Archives, images, patient splits and frozen protocol verified',flush=True)


def cache():
    import numpy as np
    import torch
    import setproctitle
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from PIL import Image,ImageOps,ImageEnhance
    from transformers import AutoModel,AutoImageProcessor
    from bloodcells.data import CellDataset,classification_tensor,read_manifest
    from scripts.run_smoke import gpu_budget,gpu_stats
    c=json.loads((ROOT/'configs/final23.json').read_text());gpu_budget(c);setproctitle.setproctitle('VLLM:Engine')
    processor=AutoImageProcessor.from_pretrained(c['dino_model'],revision=c['dino_revision'])
    model=AutoModel.from_pretrained(c['dino_model'],revision=c['dino_revision']).cuda().eval()
    directory=ROOT/c['cache_directory'];directory.mkdir(parents=True,exist_ok=True)
    features=ROOT/c['baseline'];features.mkdir(parents=True,exist_ok=True)
    capture={}
    handle=model.encoder.layer[-1].register_forward_pre_hook(lambda module,args:capture.update(tokens=args[0].detach()))
    info={}
    for split,manifest in [('train','data/splits/cnmc_train.csv'),('val',c['query_manifest'])]:
        rows=read_manifest(manifest);part=directory/f'{split}_cache.json'
        if part.exists():info[split]=json.loads(part.read_text());continue
        loader=DataLoader(CellDataset(rows=rows,mean=processor.image_mean,std=processor.image_std),batch_size=c['cache_batch'],num_workers=0,shuffle=False)
        values=[];offset=0;mmap=None
        parity=0.
        with torch.inference_mode():
            for batch in loader:
                cls=F.normalize(model(pixel_values=batch['pixel_values'].cuda()).last_hidden_state[:,0,:].float(),dim=-1)
                token=capture['tokens']
                if offset==0:
                    reconstructed=F.normalize(model.layernorm(model.encoder.layer[-1](token))[:,0,:].float(),dim=-1)
                    parity=float((reconstructed-cls).abs().max())
                    if parity>1e-5:raise ValueError('Frozen-prefix parity failed')
                if mmap is None:mmap=np.lib.format.open_memmap(directory/f'{split}_tokens.npy',mode='w+',dtype='float32',shape=(len(rows),*token.shape[1:]))
                mmap[offset:offset+len(token)]=token.cpu().numpy();values.append(cls.cpu().numpy());offset+=len(token)
                if offset%1024==0:print('Cache',split,offset,'/',len(rows),flush=True)
        mmap.flush()
        np.savez_compressed(features/f'cnmc_{split}_features.npz',features=np.concatenate(values),labels=np.array([int(r['label']) for r in rows]),sample_ids=np.array([r['sample_id'] for r in rows]))
        info[split]={'count':len(rows),'manifest_sha256':digest(ROOT/manifest),'sample_ids':[r['sample_id'] for r in rows],'parity_max_abs':parity}
        save_json(part,info[split]);print('Cached',split,len(rows),flush=True)
    save_json(directory/'cache.json',info);handle.remove()
    path=directory/'train_augmented_features.npy'
    if not path.exists():
        rows=read_manifest('data/splits/cnmc_train.csv');values=[]
        with torch.inference_mode():
            for start in range(0,len(rows),32):
                batch=[]
                for r in rows[start:start+32]:
                    with Image.open(ROOT/r['path']) as image:
                        image=ImageEnhance.Brightness(ImageOps.mirror(image.convert('RGB'))).enhance(1.05)
                        batch.append(classification_tensor(image,mean=processor.image_mean,std=processor.image_std))
                f=model(pixel_values=torch.stack(batch).cuda()).last_hidden_state[:,0,:]
                values.append(F.normalize(f.float(),dim=-1).cpu().numpy())
        np.save(path,np.concatenate(values))
    save_json(OUT/'cache_memory.json',gpu_stats())
    print('Final query and support cache ready',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True);state={'status':'running','host':socket.gethostname(),'gpu_visible':os.environ.get('CUDA_VISIBLE_DEVICES'),'scope':'classification final test and cross-source; detection migration remains separate'}
    save_json(OUT/'status.json',state)
    try:
        prepare()
        def monitored(command,name):
            subprocess.run([sys.executable,'scripts/monitor_remote_job.py','--output',str(OUT/f'{name}_memory.json'),'--',*command],cwd=ROOT,check=True)
        if not (OUT/'cache_done.json').exists():
            monitored([sys.executable,'scripts/run_final23.py','--cache'],'cache_process');save_json(OUT/'cache_done.json',{'status':'passed'})
        if not (OUT/'classification/comparison.json').exists():
            monitored([sys.executable,'scripts/run_adaptation.py','--config','configs/final23.json','--stage','experiment'],'adaptation_process')
        subprocess.run([sys.executable,'scripts/report_final23.py'],cwd=ROOT,check=True)
        state['status']='passed'
    except Exception as e:state.update(status='failed',error=str(e));raise
    finally:save_json(OUT/'status.json',state)


if __name__=='__main__':
    cache() if '--cache' in sys.argv else main()
