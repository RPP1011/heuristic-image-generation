"""Independent non-neural COCO experiment. Only public COCO pixels enter the fit."""
import torch as t, torch.nn.functional as F, numpy as np, json, time, os, sys
from pathlib import Path
t.set_grad_enabled(False)
t.set_num_threads(3);t.manual_seed(51)
t.backends.cuda.matmul.allow_tf32=True
def log(*s):print(time.strftime('%H:%M:%S'),*s,flush=True)
def images(ids):
    buf=[]
    for i in ids:
        a=np.load(f'p{i}.npy')
        buf.append(t.as_tensor(a,device='cuda').permute(0,3,1,2))
    return t.cat(buf).float()/255
def box(x,r):return F.avg_pool2d(x,2*r+1,1,r,count_include_pad=False)
def grid(x):return x.flatten(2).transpose(1,2)
def cells(x):return grid(F.pixel_unshuffle(x,4))
def pixels(x):return F.pixel_shuffle(x.reshape(-1,1024,48).transpose(1,2).reshape(-1,48,32,32),4)
def distance(x,c):
    return x.square().sum(-1,True)+c.square().sum(-1)-2*x@c.T
def stats(x,s):
    # Color, local and broader context, two gradient scales and edge histograms.
    g=box(x,2 if s>.10 else 1)
    mono=g.mean(1,True)
    a=F.avg_pool2d(x,4,4); b=box(a,2);c=box(a,5)
    def edges(z):
        u=F.pad(z,(1,1,1,1),mode='replicate')
        dx=u[:,:,1:-1,2:]-u[:,:,1:-1,:-2]
        dy=u[:,:,2:,1:-1]-u[:,:,:-2,1:-1]
        return t.cat((dx,dy,(dx+dy)*.707,(dx-dy)*.707),1)
    e=edges(mono)
    hist=F.avg_pool2d(t.cat([e.clamp_min(0),(-e).clamp_min(0)],1),4,4)
    spatial=edges(a.mean(1,True));context=edges(b.mean(1,True))
    z=grid(t.cat([a,b,a-b,b-c,spatial,context,hist,box(hist,2)],1))
    s0=cells(x)-grid(a).repeat_interleave(16,-1)
    s1=cells(g)-grid(a).repeat_interleave(16,-1)
    return z,s0/s,s1/s
def fit_centers(x,s):
    z=stats(x[:384]+s*t.randn_like(x[:384]),s)[0].flatten(0,1)[::3]
    avg=z.mean(0);std=z.std(0).clamp_min(.01)
    z=((z-avg)/std).clamp(-4,4)
    k=128
    c=z[t.randperm(len(z),device='cuda')[:k]]
    for _ in range(12):
        lab=distance(z,c).argmin(1)
        sums=t.zeros_like(c).index_add_(0,lab,z)
        n=t.bincount(lab,minlength=k).unsqueeze(1)
        c=t.where(n>2,sums/n.clamp_min(1),c)
    return avg,std,c
def design(x,s,fit):
    avg,std,c=fit
    z,d,h=stats(x,s)
    z=((z-avg)/std).clamp(-4,4)
    # Radial basis assignments under shared spherical covariance, Hellinger map.
    phi=(-distance(z,c)/5).softmax(-1).sqrt()
    e=h.square().mean(-1,True).add(.01).sqrt()
    v=t.cat([z[:,:,:12],z[:,:,20:28],e,h.view(*h.shape[:2],3,16).mean(2)],2)
    # Normalized linear attention. One summary per image, no token-pair matrix.
    att=(phi@(phi.mT@v))/(phi@phi.sum(1).unsqueeze(-1)).clamp_min(1e-6)
    base=t.cat([t.ones_like(e),z,d,h,d/(1+e),h/(1+e),e,z*e],-1)
    def extra(r):
        return t.cat([r,(v-r).square(),d*r[:,:,20:21],h*r[:,:,20:21]],-1)
    return [b.flatten(0,1) for b in (base,extra(v.mean(1,True).expand_as(v)),extra(att))]
def estimate(x,s,state):
    fit,ws=state
    b=design(x,s,fit)
    return t.stack([x+s*pixels((b[0] if i==0 else t.cat([b[0],b[i]],1))@w) for i,w in enumerate(ws)])
noise_levels=[.20,.105,.055,.028]
def train(x,s):
    fit=fit_centers(x,s)
    gram=None
    for a in x.split(48):
        noise=t.randn_like(a)
        blocks=design(a+s*noise,s,fit)
        v=t.cat(blocks,1)
        y=cells(-noise).flatten(0,1)
        if gram is None:
            gram=t.zeros(v.shape[1],v.shape[1],device=x.device,dtype=t.float64)
            rhs=t.zeros(v.shape[1],48,device=x.device,dtype=t.float64)
        gram+=(v.T@v)
        rhs+=(v.T@y)
    idx=t.arange(len(gram),device=x.device).split([a.shape[1] for a in blocks])
    ws=[]
    for k in range(3):
        ii=idx[0] if k==0 else t.cat([idx[0],idx[k]])
        g=gram[ii][:,ii]
        g.diagonal().add_(.001*g.diagonal().clamp_min(gram[0,0]*.001))
        ws.append(t.linalg.solve(g,rhs[ii]).float())
    return fit,ws
if __name__=='__main__':
    ids=list(range(int(sys.argv[1])))
    x=images(ids)
    meta=lambda i:json.loads(Path(f'cap{i}.json').read_text())
    valid=meta(-1)
    vr={a for a,b in valid}
    assert not any(a in vr for i in ids for a,b in meta(i))
    holdout=images([-1])
    log('train',x.shape,'holdout',holdout.shape)
    mse=[];params={}
    for i,s in enumerate(noise_levels):
        state=train(x,s)
        fit,ws=state
        for j,a in enumerate([*fit,*ws]):params[f'l{i}_{j}']=a.cpu().numpy()
        np.savez('params.npz',**params)
        scores=[]
        for batch in holdout.split(32):
            out=estimate(batch+s*t.randn_like(batch),s,state).clamp(0,1)
            scores.append((out-batch).square().mean((2,3,4)))
        mse.append(t.cat(scores,1).cpu().numpy())
        log('held-out PSNR',s,(-10*np.log10(mse[-1])).mean(1))
    np.savez('metrics.npz',mse=np.stack(mse),ntrain=len(x),ids=[i for i,_ in valid])
    log('done')
