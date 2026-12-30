"""Statistical sampler. Torch provides tensor math, resizing and GPU linear algebra."""
import numpy as np
import torch as t
from torch.nn.functional import interpolate,pad
from pathlib import Path
import os

D="cuda" if t.cuda.is_available() else "cpu"
t.set_num_threads(4)
def tensor(a):
    return t.as_tensor(a,device=D).float()

def read(fn):
    with np.load(fn,allow_pickle=False) as z:
        return {k:tensor(z[k]) for k in z.files}

def save(fn,m):
    fn=Path(fn)
    tmp=fn.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**{k:v.cpu().numpy() for k,v in m.items()})
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,fn)

def up(x,s):
    return interpolate(x,size=(s,s),mode="bilinear",align_corners=False)

def pool(x,s):
    n,c,h,w=x.shape
    return x.reshape(n,c,s,h//s,s,w//s).mean((3,5))

def closest(a,b):
    offset=b.square().sum(1)
    return t.cat([(offset-2*(x@b.T)).argmin(1) for x in a.split(16384)])

def descriptor(lo):
    g=lo.mean(1,keepdim=True)
    p=pad(g,(2,2,2,2),mode='replicate').unfold(2,5,1).unfold(3,5,1).reshape(-1,25)
    x=p-p[:,12:13]
    scale=(x.square().mean(1,keepdim=True)+.035**2).sqrt()
    return x/scale,scale

def enhance(lo,bank,s,strength,noise,rng):
    x,scale=descriptor(lo)
    key=closest(x,bank[f'c{s}'])
    reg=bank[f'w{s}']
    pred=t.cat([t.bmm(a[:,None],reg[b]).squeeze(1) for a,b in zip(x.split(32768),key.split(32768))])
    if noise:
        z=t.randn(len(key),1,4,device=D,generator=rng)
        texture=t.bmm(z,bank[f'l{s}'][key]).squeeze(1)
        support=((1-lo.mean(1)).reshape(-1,1)*8).clamp(0,1)
        pred+=noise*texture*support
    y=(pred*scale).view(len(lo),s//2,s//2,2,2).transpose(2,3).reshape(-1,1,s,s)
    return (up(lo,s)+strength*y).clamp(0,1)

def sample(m,bank,n,seed,temperature=1.,stage=2):
    rng=t.Generator(device=D).manual_seed(int(seed))
    style=t.multinomial(m["prob"],n,replacement=True,generator=rng)
    z=t.randn(n,m["axes"].shape[1],device=D,generator=rng)*temperature
    fields=m["mean"][style]+t.bmm((z*m["scale"][style])[:,None],m["axes"][style].float()).squeeze(1)
    fine=fields[:,1024:].reshape(n,2,32,32) if fields.shape[1]>1024 else None
    fields=fields[:,:1024].reshape(n,16,16,4).permute(0,3,1,2)
    gain,noise,edge=m["params"].tolist()
    def render(s):
        f=up(fields,s)
        if fine is not None and s==32:
            f=t.cat([fine[:,:1],f[:,1:]+fine[:,1:]],1)
        alpha=(.5+f[:,:1]*edge*s/32).clamp(0,1)
        return 1-alpha*(1-f[:,1:].clamp(0,1))
    lo=render(16)
    if stage==0: return up(lo,64)
    mid=enhance(lo,bank,32,gain,noise,rng)
    mix=.35 if fine is None else .82
    mid=(1-mix)*mid+mix*render(32)
    if stage==1: return up(mid,64)
    return enhance(mid,bank,64,gain,noise,rng)

def pixels(x):
    return (x.permute(0,2,3,1).clamp(0,1)*255).round().byte().cpu().numpy()
