"""Inference and input-times-gradient explanations for fixed trial-0 models."""
import base64
import io
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image,ImageDraw,ImageOps
from bloodcells.data import classification_tensor
from bloodcells.adaptation import LoRALinear,EpisodicProjection,proto_logits
from scripts.run_smoke import gpu_budget


def png_base64(image):
    stream=io.BytesIO();image.save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()


class DemoEngine:
    def __init__(self,run='runs/week21/classification',shot=20):
        from transformers import AutoImageProcessor,AutoModel
        from ultralytics import YOLO
        c=json.loads((ROOT/run/'run_config.json').read_text())
        gpu_budget(c)
        self.config=c;self.shot=shot
        self.processor=AutoImageProcessor.from_pretrained(c['dino_model'],revision=c['dino_revision'],local_files_only=True)
        self.model=AutoModel.from_pretrained(c['dino_model'],revision=c['dino_revision'],local_files_only=True).cuda().eval()
        self.model.requires_grad_(False)
        block=self.model.encoder.layer[-1]
        block.attention.q_proj=LoRALinear(block.attention.q_proj,c['lora_rank'],c['lora_alpha'])
        block.attention.v_proj=LoRALinear(block.attention.v_proj,c['lora_rank'],c['lora_alpha'])
        self.lora=torch.load(ROOT/run/f'lora_trial0_{shot}shot.pt',map_location='cpu',weights_only=True)
        self.proto=torch.load(ROOT/run/f'protonet_trial0_{shot}shot.pt',map_location='cpu',weights_only=True)
        self.projection=EpisodicProjection(hidden=c['projection_hidden']).cuda().eval()
        self.projection.load_state_dict(self.proto['projection'])
        with torch.no_grad():
            for name,p in block.named_parameters():
                if name in self.lora['adapters']:p.copy_(self.lora['adapters'][name])
        self.model.requires_grad_(False);self.projection.requires_grad_(False)
        values=np.load(ROOT/c['baseline']/'cnmc_train_features.npz')
        index={str(s):i for i,s in enumerate(values['sample_ids'])}
        support_ids=self.proto['support_ids']
        if support_ids!=self.lora['support_ids']:raise ValueError('Demo supports not matched')
        self.support=torch.from_numpy(values['features'][[index[s] for s in support_ids]]).cuda()
        self.labels=torch.tensor([0]*shot+[1]*shot,device='cuda')
        centers=np.stack([self.support.cpu().numpy()[self.labels.cpu().numpy()==v].mean(0) for v in [0,1]])
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        self.centers=torch.from_numpy(centers).cuda()
        self.head=F.normalize(self.lora['head'].cuda(),dim=-1)
        detector=json.loads((ROOT/c['baseline']/'detector.json').read_text())
        self.detector=YOLO(detector['best_checkpoint'])

    def logits(self,x,method):
        enabled=method=='lora'
        for module in [self.model.encoder.layer[-1].attention.q_proj,self.model.encoder.layer[-1].attention.v_proj]:
            module.scale=self.config['lora_alpha']/self.config['lora_rank'] if enabled else 0.
        embedding=F.normalize(self.model(pixel_values=x).last_hidden_state[:,0,:].float(),dim=-1)
        if method=='lora':return self.config['logit_scale']*embedding@self.head.T
        if method=='protonet':return proto_logits(self.projection(self.support),self.labels,self.projection(embedding),self.config['logit_scale'])
        if method=='baseline':return embedding@self.centers.T
        raise ValueError('Unknown method')

    def classify(self,image,method='protonet',explain=True):
        x=classification_tensor(image,mean=self.processor.image_mean,std=self.processor.image_std).unsqueeze(0).cuda()
        x.requires_grad_(explain)
        with torch.set_grad_enabled(explain):
            logits=self.logits(x,method)
            p=logits.softmax(-1)[0]
            label=int(p[1].detach()>=.5)
            result={'label':label,'label_vi':'Bất thường' if label else 'Bình thường','score_abnormal_uncalibrated':float(p[1].detach()),'method':method,'shots_per_class':self.shot}
            if explain:
                gradient=torch.autograd.grad(logits[0,label],x)[0]
                heat=(gradient*x).abs().sum(1)[0].detach().float().cpu().numpy()
                heat/=max(float(np.quantile(heat,.99)),1e-12)
                heat=np.clip(heat,0,1)
                # Remove the same padding used by classification_tensor.
                thumb=ImageOps.contain(image.convert('RGB'),(224,224),Image.Resampling.BICUBIC)
                left,top=(224-thumb.width)//2,(224-thumb.height)//2
                heat=heat[top:top+thumb.height,left:left+thumb.width]
                heat=np.asarray(Image.fromarray((heat*255).astype('uint8')).resize(image.size,Image.Resampling.BILINEAR))/255
                from matplotlib import colormaps
                color=colormaps['inferno'](heat)[...,:3]
                rgb=np.asarray(image.convert('RGB'),dtype=float)/255
                alpha=.55*heat[...,None]
                overlay=Image.fromarray(np.uint8(np.clip((1-alpha)*rgb+alpha*color,0,1)*255))
                result['heatmap']=png_base64(overlay)
                result['explanation']={'method':'absolute_input_times_gradient','target_class':label,'is_causal_or_segmentation':False,'finite':bool(np.isfinite(heat).all()),'nonzero_pixels':int((heat>0).sum())}
        return result

    def analyze(self,image,mode,method):
        if method not in ['baseline','protonet','lora'] or mode not in ['cell','smear']:raise ValueError('Unsupported mode or model')
        image=ImageOps.exif_transpose(image).convert('RGB')
        if max(image.size)>1600:image.thumbnail((1600,1600))
        if mode=='cell':
            result=self.classify(image,method)
            return {'mode':mode,'original':png_base64(image),'cells':[result],'warning':'Nguyên mẫu nghiên cứu; điểm số chưa hiệu chuẩn, không dùng để chẩn đoán.'}
        p=self.detector.predict(image,conf=.25,max_det=10,imgsz=640,device=0,verbose=False)[0]
        annotated=image.copy();draw=ImageDraw.Draw(annotated);cells=[]
        for i,(box,score) in enumerate(zip(p.boxes.xyxy.cpu().tolist(),p.boxes.conf.cpu().tolist())):
            x1,y1,x2,y2=map(int,box)
            x1,y1,x2,y2=max(0,x1),max(0,y1),min(image.width,x2),min(image.height,y2)
            if x2<=x1 or y2<=y1:continue
            crop=image.crop((x1,y1,x2,y2))
            result=self.classify(crop,method)
            result.update({'box_xyxy':[x1,y1,x2,y2],'wbc_confidence':score,'crop':png_base64(crop)})
            cells.append(result);draw.rectangle([x1,y1,x2,y2],outline='#22d3ee',width=3);draw.text((x1+3,y1+3),f'WBC {i+1}',fill='#111111',stroke_width=1,stroke_fill='#ffffff')
        return {'mode':mode,'original':png_base64(annotated),'cells':cells,'warning':'Chế độ ảnh nhiều tế bào chỉ minh họa tích hợp. Chưa xác thực phân loại bệnh lý trên BCCD; tối đa 10 vùng.'}
