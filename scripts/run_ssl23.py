"""Unlabeled-only SSL training; evaluation is a distinct subsequent stage."""
import argparse
import copy
import csv
import hashlib
import json
import math
import random
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_smoke import save_json,gpu_budget,gpu_stats
OUT=ROOT/'runs/ssl23'


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'data/splits/cnmc_train.csv').open() as stream:rows=list(csv.DictReader(stream))
    if len(rows)!=3455 or len({r['sample_id'] for r in rows})!=3455:raise ValueError('Unexpected training split')
    items=[]
    for r in rows:
        if r['split']!='train' or r['status']!='retained':raise ValueError('Only retained train images allowed')
        if digest(ROOT/r['path'])!=r['sha256']:raise ValueError('Image changed')
        items.append({k:r[k] for k in ['sample_id','path','sha256']})
    save_json(OUT/'unlabeled_train.json',items)
    sources=['configs/ssl23.json','bloodcells/ssl.py','scripts/run_ssl23.py','runs/ssl23/unlabeled_train.json','data/splits/cnmc_train.csv']
    hashes={p:digest(ROOT/p) for p in sources};path=OUT/'protocol.lock.json'
    if path.exists():
        if json.loads(path.read_text())['sha256']!=hashes:raise ValueError('SSL protocol changed')
    else:save_json(path,{'sha256':hashes,'unlabeled_images':3455,'no_labels_in_training_dataset':True,'initialization':'Pinned pretrained DINOv2; continued domain SSL, not random initialization','excluded_from_training':['cnmc_val','cnmc_test','aml_external_test','bccd'],'objectives':['DINO cross-view CLS','iBOT masked patch','KoLeo'],'references':['https://github.com/facebookresearch/dinov2','https://github.com/facebookresearch/dinov2/blob/main/dinov2/train/ssl_meta_arch.py']})


def train(smoke=False):
    import numpy as np
    import torch,setproctitle
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModel,AutoImageProcessor
    from bloodcells.ssl import SSLHead,CenteredLoss,UnlabeledCrops,patch_mask,koleo,ema_update
    c=json.loads((ROOT/'configs/ssl23.json').read_text());setproctitle.setproctitle(c['process_name']);gpu_budget(c)
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
    dataset=UnlabeledCrops(OUT/'unlabeled_train.json',ROOT,c['local_views'])
    generator=torch.Generator().manual_seed(c['seed'])
    loader=DataLoader(dataset,batch_size=c['batch_size'],shuffle=True,drop_last=False,num_workers=c['workers'],pin_memory=True,persistent_workers=True,generator=generator)
    backbone=AutoModel.from_pretrained(c['model'],revision=c['revision'],local_files_only=True,attn_implementation='sdpa').cuda()
    student=nn.ModuleDict({'backbone':backbone,'head':SSLHead(prototypes=c['prototypes']).cuda()})
    teacher=copy.deepcopy(student).eval().requires_grad_(False)
    initial=torch.cat([p.detach().flatten()[:64] for p in backbone.parameters()]).cpu()
    cls_loss=CenteredLoss(c['prototypes'],c['student_temperature']).cuda();patch_loss=CenteredLoss(c['prototypes'],c['student_temperature']).cuda()
    opt=torch.optim.AdamW([{'params':student['backbone'].parameters(),'lr':c['backbone_lr']},{'params':student['head'].parameters(),'lr':c['head_lr']}],weight_decay=c['weight_decay'])
    history=[];start_epoch=0;step=0
    resume=OUT/'training.pt'
    if resume.exists() and not smoke:
        state=torch.load(resume,map_location='cpu',weights_only=False)
        student.load_state_dict(state['student']);teacher.load_state_dict(state['teacher']);opt.load_state_dict(state['optimizer']);cls_loss.load_state_dict(state['cls_loss']);patch_loss.load_state_dict(state['patch_loss'])
        history=state['history'];start_epoch=state['epoch'];step=state['step']
        random.setstate(state['random']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda']);generator.set_state(state['loader_rng'])
    total_steps=c['epochs']*math.ceil(len(loader)/c['accumulation'])
    processor=AutoImageProcessor.from_pretrained(c['model'],revision=c['revision'],local_files_only=True)
    for epoch in range(start_epoch,1 if smoke else c['epochs']):
        student.train();teacher.eval();opt.zero_grad(set_to_none=True)
        sums={k:0. for k in ['loss','dino','ibot','koleo','teacher_entropy','feature_std']};seen=set();batches=0;t0=time.monotonic()
        temperature=c['teacher_temperature_start']+(c['teacher_temperature_end']-c['teacher_temperature_start'])*min(epoch/3,1.)
        for number,batch in enumerate(loader):
            seen.update(batch['sample_id']);b=len(batch['sample_id'])
            g=batch['global'].transpose(0,1).flatten(0,1).cuda(non_blocking=True)
            local=batch['local'].transpose(0,1).flatten(0,1).cuda(non_blocking=True)
            mask=patch_mask(2*b,256,c['mask_ratio'],'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                with torch.no_grad():
                    t=teacher['backbone'](pixel_values=g).last_hidden_state
                    tc=teacher['head'](t[:,0]);tp=teacher['head'](t[:,1:][mask])
                    target_cls=cls_loss.targets(tc,temperature);target_patch=patch_loss.targets(tp,temperature)
                sg=student['backbone'](pixel_values=g,bool_masked_pos=mask).last_hidden_state
                sl=student['backbone'](pixel_values=local).last_hidden_state[:,0]
                global_logits=student['head'](sg[:,0]).chunk(2)
                local_logits=student['head'](sl).chunk(c['local_views'])
                targets=target_cls.chunk(2)
                terms=[cls_loss(global_logits[0],targets[1]),cls_loss(global_logits[1],targets[0])]
                terms.extend(cls_loss(s,tg) for s in local_logits for tg in targets)
                dino=torch.stack(terms).mean()
                ibot=patch_loss(student['head'](sg[:,1:][mask]),target_patch)
                kl=torch.stack([koleo(z) for z in sg[:,0].chunk(2)]).mean()
                loss=dino+c['ibot_weight']*ibot+c['koleo_weight']*kl
            if not torch.isfinite(loss):raise ValueError('Non-finite SSL objective')
            # Correctly average the final short accumulation group as well.
            group_start=(number//c['accumulation'])*c['accumulation']
            group_size=min(c['accumulation'],len(loader)-group_start)
            (loss/group_size).backward()
            cls_loss.update(tc);patch_loss.update(tp)
            if (number+1)%c['accumulation']==0 or number+1==len(loader) or smoke:
                if epoch<c['freeze_prototypes_epochs']:student['head'].prototypes.grad=None
                grad=nn.utils.clip_grad_norm_(student.parameters(),3.)
                if not torch.isfinite(grad):raise ValueError('Non-finite SSL gradient')
                fraction=step/max(total_steps-1,1);schedule=.5*(1+math.cos(math.pi*fraction))
                warmup=min((step+1)/max(math.ceil(len(loader)/c['accumulation']),1),1.)
                for group,lr in zip(opt.param_groups,[c['backbone_lr'],c['head_lr']]):group['lr']=lr*(.1+.9*schedule)*warmup
                opt.step();opt.zero_grad(set_to_none=True)
                momentum=1-(1-c['teacher_momentum'])*schedule
                ema_update(student,teacher,momentum);step+=1
            with torch.no_grad():
                entropy=-(target_cls*target_cls.clamp_min(1e-8).log()).sum(-1).mean()
                std=F.normalize(sg[:b,0].float(),dim=-1).std(0).mean()
            values=[loss,dino,ibot,kl,entropy,std]
            for k,v in zip(sums,values):sums[k]+=float(v.detach())
            batches+=1
            if (number+1)%25==0:print(f'SSL epoch {epoch+1}/{c["epochs"]}: batch {number+1}/{len(loader)} loss={float(loss.detach()):.4f}',flush=True)
            if smoke:
                after=torch.cat([p.detach().flatten()[:64] for p in student['backbone'].parameters()]).cpu()
                delta=float((after-initial).abs().max())
                if delta<=0:raise ValueError('Backbone weights did not update')
                if any(p.grad is not None for p in teacher.parameters()):raise ValueError('Teacher must have no gradients')
                save_json(OUT/'smoke.json',{'status':'passed','backbone_parameter_update_max_abs':delta,'teacher_no_grad':True,'batch_size':b,'mask_patches_per_image':int(mask[0].sum()),'losses':{k:v/batches for k,v in sums.items()},'memory':gpu_stats()})
                print('Full-backbone SSL smoke passed',flush=True);return
        if len(seen)!=len(dataset):raise ValueError('Not every unlabeled training image was visited')
        stats={'epoch':epoch+1,'unique_images':len(seen),'optimizer_steps_total':step,'seconds':time.monotonic()-t0,**{k:v/batches for k,v in sums.items()}}
        if stats['feature_std']<.001:raise ValueError('Feature diversity collapsed')
        history.append(stats);save_json(OUT/'history.json',history)
        state={'student':student.state_dict(),'teacher':teacher.state_dict(),'optimizer':opt.state_dict(),'cls_loss':cls_loss.state_dict(),'patch_loss':patch_loss.state_dict(),'history':history,'epoch':epoch+1,'step':step,'random':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'loader_rng':generator.get_state()}
        temporary=OUT/'training.partial.pt';torch.save(state,temporary);temporary.replace(resume)
        if epoch+1 in c['checkpoint_epochs']:
            path=OUT/f'teacher_epoch{epoch+1}';teacher['backbone'].save_pretrained(path);processor.save_pretrained(path)
        print('SSL epoch completed:',json.dumps(stats),flush=True)
    after=torch.cat([p.detach().flatten()[:64] for p in student['backbone'].parameters()]).cpu()
    save_json(OUT/'training_summary.json',{'status':'passed','config':c,'unique_unlabeled_images':len(dataset),'epochs':len(history),'optimizer_steps':step,'student_trainable_parameters':sum(p.numel() for p in student['backbone'].parameters() if p.requires_grad),'sampled_backbone_parameter_change_max_abs':float((after-initial).abs().max()),'teacher_parameters_require_grad':any(p.requires_grad for p in teacher.parameters()),'labels_used_for_ssl':False,'test_or_external_used':False,'history':history,'memory':gpu_stats()})


def main():
    prepare();state={'status':'running','training_labels_used':False,'test_used':False};save_json(OUT/'status.json',state)
    try:
        for action in ['smoke','train']:
            marker=OUT/('smoke.json' if action=='smoke' else 'training_summary.json')
            if not marker.exists():subprocess.run([sys.executable,'scripts/monitor_remote_job.py','--output',str(OUT/f'{action}_memory.json'),'--',sys.executable,'scripts/run_ssl23.py','--stage',action],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'scripts/evaluate_ssl23.py'],cwd=ROOT,check=True)
        state['status']='passed'
    except Exception as e:state.update(status='failed',error=str(e));raise
    finally:save_json(OUT/'status.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['smoke','train']);args=p.parse_args()
    train(args.stage=='smoke') if args.stage else main()
