"""Single-GPU DINOv2-style domain adaptation: DINO CLS, masked iBOT, KoLeo.

Independent compact implementation inspired by Meta's Apache-2.0 DINOv2
objectives. Not an exact reproduction of the original large-scale recipe.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


class SSLHead(nn.Module):
    def __init__(self,dim=384,hidden=1024,bottleneck=256,prototypes=2048):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(dim,hidden),nn.GELU(),nn.Linear(hidden,bottleneck))
        self.prototypes=nn.Parameter(torch.randn(prototypes,bottleneck)*.02)

    def forward(self,x):
        z=F.normalize(self.mlp(x).float(),dim=-1)
        return F.linear(z,F.normalize(self.prototypes.float(),dim=-1))


class CenteredLoss(nn.Module):
    def __init__(self,prototypes,student_temperature=.1,momentum=.9):
        super().__init__()
        self.register_buffer('center',torch.zeros(1,prototypes))
        self.student_temperature=student_temperature;self.momentum=momentum

    @torch.no_grad()
    def targets(self,logits,temperature):return ((logits.float()-self.center)/temperature).softmax(-1)

    @torch.no_grad()
    def update(self,logits):self.center.lerp_(logits.detach().float().mean(0,keepdim=True),1-self.momentum)

    def forward(self,student,teacher_prob):
        return -(teacher_prob.detach()*F.log_softmax(student.float()/self.student_temperature,dim=-1)).sum(-1).mean()


def koleo(features):
    z=F.normalize(features.float(),dim=-1)
    similarity=z@z.T
    similarity=similarity.masked_fill(torch.eye(len(z),device=z.device,dtype=torch.bool),-float('inf'))
    nearest=similarity.argmax(-1)
    distance=(z-z[nearest]).square().sum(-1).clamp_min(1e-8).sqrt()
    return -distance.log().mean()


@torch.no_grad()
def ema_update(student,teacher,momentum):
    for a,b in zip(student.parameters(),teacher.parameters(),strict=True):b.lerp_(a,1-momentum)


def patch_mask(batch,patches,ratio,device):
    count=max(1,min(patches-1,round(patches*ratio)))
    order=torch.rand(batch,patches,device=device).argsort(-1)
    mask=torch.zeros(batch,patches,device=device,dtype=torch.bool)
    mask.scatter_(1,order[:,:count],True)
    return mask


def foreground_crop(image):
    a=np.asarray(image.convert('RGB'));ys,xs=np.where(a.max(-1)>12)
    if not len(xs):return image.convert('RGB')
    margin=max(2,round(.1*max(xs.max()-xs.min()+1,ys.max()-ys.min()+1)))
    return image.crop((max(0,int(xs.min())-margin),max(0,int(ys.min())-margin),min(image.width,int(xs.max())+margin+1),min(image.height,int(ys.max())+margin+1))).convert('RGB')


class UnlabeledCrops(Dataset):
    def __init__(self,manifest,root,local_views=4):
        from torchvision import transforms as T
        self.items=json.loads(Path(manifest).read_text());self.root=Path(root);self.local_views=local_views
        if any(set(row)!={'sample_id','path','sha256'} for row in self.items):raise ValueError('SSL input must contain only IDs, paths and image hashes')
        normalize=T.Normalize((.485,.456,.406),(.229,.224,.225))
        def pipeline(size,scale,blur):
            return T.Compose([T.RandomResizedCrop(size,scale=scale,ratio=(.8,1.25),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.RandomVerticalFlip(),T.RandomApply([T.ColorJitter(.3,.3,.2,.05)],p=.8),T.RandomGrayscale(p=.1),T.RandomApply([T.GaussianBlur(9,sigma=(.1,1.5))],p=blur),T.ToTensor(),normalize])
        self.global1=pipeline(224,(.6,1.),.8);self.global2=pipeline(224,(.6,1.),.2)
        self.local=pipeline(98,(.3,.6),.5)

    def __len__(self):return len(self.items)

    def __getitem__(self,i):
        from PIL import Image
        row=self.items[i]
        with Image.open(self.root/row['path']) as image:image=foreground_crop(image.convert('RGB'))
        return {'global':torch.stack([self.global1(image),self.global2(image)]),'local':torch.stack([self.local(image) for _ in range(self.local_views)]),'sample_id':row['sample_id']}
