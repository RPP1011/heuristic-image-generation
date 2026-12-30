"""A block-structured, non-neural generative model for 64x64 catalog photos."""
from data import CLASSES, MATERIALS
from pathlib import Path
import numpy as np
import torch as t
from engine import D,tensor,pool,up,save,read,pixels
from fit import kmeans

# geometry, pigment (tone, two opponent colors, spatial chroma),
# low-frequency illumination, material response, texture layout
blocks={'geometry':slice(0,28),'pigment':slice(28,43),'shading':slice(43,45),
        'material':slice(45,48),'texture':slice(48,72)}
def grid(n):
    x=(t.arange(n,device=D)+.5)*2/n-1
    y,x=t.meshgrid(x,x,indexing='ij')
    return t.stack([x,y],0)

def load(c):
    with np.load(f'factor_set{c}.npz') as z:
        counts=z['counts'].tolist()
        photos=tensor(z['rgb']).permute(0,3,1,2)/255
        tags=t.as_tensor(z['labels'],device=D)
        return (*photos.split(counts),tensor(z['fields']),tensor(z['high']),tags,counts)

def pca(x,rank,key,m):
    x=x.flatten(1)
    mu=x.mean(0)
    x=x-mu
    _,vec=t.linalg.eigh(x.T@x/(len(x)-1))
    weight=vec[:,-rank:].flip(1).T.contiguous()
    m[key+'0']=mu
    m[key+'1']=weight
    return x@weight.T

def fields(rgb,coarse,fine):
    """Separate geometry, object color, broad shading and two spatial frequency bands."""
    m={}
    sd=fine[:,0]
    g=pca(sd.clamp(-.52,.52),28,'shape',m)
    # Estimate brightness in the interior and fit its affine trend by weighted least squares.
    w=(sd*12-.4).clamp(0,1)
    w=w/w.sum((1,2),keepdim=True).clamp_min(1)
    xy=grid(32)
    coord=t.cat([t.ones_like(xy[:1]),xy]).flatten(1).T
    X=coord.T[None]*w.flatten(1)[:,None]
    beta=t.linalg.solve(X@coord+1e-4*t.eye(3,device=D),X@fine[:,1].reshape(-1,1024,1)).squeeze(-1)
    field=(beta@coord.T).reshape(-1,32,32)
    residual=fine[:,1]-field
    scale=(w*residual.square()).sum((1,2)).sqrt().clamp_min(.015)
    # Dampen distant background in extrapolated residuals.
    pattern=(residual/scale[:,None,None]).clamp(-4,4)*(.95+sd*2).clamp(0,1)
    tex=pca(pattern,24,'pattern',m)
    color=coarse[:,:,:,1:]
    chroma=(color-color.mean(3,keepdim=True))[:,:,:,:2]
    mean=(pool(w[:,None],16)[:,0,:,:,None]*4*chroma).sum((1,2))
    color_axes=pca(chroma-mean[:,None,None,:],12,'chroma',m)
    # Log RMS of contrast and two detail bands. Exclude the white backdrop.
    gray=rgb.mean(1,keepdim=True)
    interior=up(sd[:,None],64).mul(12).sub(1.5).clamp(0,1)
    interior/=interior.sum((2,3),keepdim=True).clamp_min(1)
    a=up(pool(gray,32),64)
    b=up(pool(gray,16),64)
    def energy(x):
        return (x.square()*interior).sum((1,2,3)).sqrt().clamp(.004,.22)
    mat=t.stack([scale,energy(gray-a),energy(a-b)],1).log()
    return t.cat([g,beta[:,:1],mean,color_axes,beta[:,1:],mat,tex],1),m

def fit(z,tags,decoder,k,seed):
    t.manual_seed(seed)
    m=dict(decoder)
    # Normalize each group separately to avoid distance-field scale dominating style selection.
    def whiten(a):
        return (a-a.mean(0))/a.std(0).clamp_min(1e-5)
    x=t.cat([whiten(z[:,:6]),whiten(z[:,28:31])*1.25,whiten(z[:,45:48])*.6],1)
    _,labels=kmeans(x,k,24)
    one=t.eye(k,device=D)[labels]
    cnt=one.sum(0)
    # Reassign tiny clusters, preserving all fit observations.
    keep=cnt>=18
    centers=(one.T@x/cnt[:,None].clamp_min(1))[keep]
    labels=t.cdist(x,centers).argmin(1)
    one=t.eye(len(centers),device=D)[labels]
    cnt=one.sum(0)
    H=t.eye(len(MATERIALS),device=D)[tags]
    prob=(one.T@H)/cnt[:,None]
    # Within-style material offsets with shrinkage for rare tags.
    R=H-prob[labels]
    effect=t.linalg.solve(R.T@R+12*t.eye(len(MATERIALS),device=D),R.T@z[:,45:48])
    effect-=((H.mean(0)[None]@effect)).clone()
    z=z.clone()
    z[:,45:48]-=effect[tags]
    mu=one.T@z/cnt[:,None]
    x=z-mu[labels]
    sd=x.std(0).clamp_min(1e-5)
    x=x/sd
    # Block coordinates are jointly sampled, then separately decoded.
    cov=t.stack([x[labels==i].T@x[labels==i]/(cnt[i]-1) for i in range(len(cnt))])
    pooled=x.T@x/(len(x)-1)
    cov=.9*cov+.1*pooled+.0001*t.eye(z.shape[1],device=D)
    m.update(mean=mu,root=t.linalg.cholesky(cov)*sd[None,:,None],weight=cnt/cnt.sum(),
             material_prob=prob,effect=effect,tag_counts=H.sum(0))
    return m

def draw(m,n,seed):
    rng=t.Generator(device=D).manual_seed(seed)
    ix=t.multinomial(m['weight'],n,replacement=True,generator=rng)
    tags=t.multinomial(m['material_prob'][ix],1,generator=rng).flatten()
    latent=t.randn(n,72,1,device=D,generator=rng)
    z=m['mean'][ix]+(m['root'][ix]@latent).squeeze(-1)
    z[:,45:48]+=m['effect'][tags]
    noise=t.randn(n,64,64,device=D,generator=rng)
    return z,noise,tags,ix

def unpack(m,z,noise):
    def field(key,a):return m[key+'0']+a@m[key+'1']
    sd=field('shape',z[:,:28]).view(-1,1,32,32)
    c=field('chroma',z[:,31:43]).reshape(-1,16,16,2).permute(0,3,1,2)
    c=up(c,64)+z[:,29:31,None,None]
    c=t.cat([c,-c.sum(1,keepdim=True)],1)
    pigment=c+z[:,28:29,None,None]
    shade=(z[:,43:45,None,None]*grid(64)).sum(1,keepdim=True)
    mat=z[:,45:48,None,None].exp().clamp(.002,.35)
    pattern=field('pattern',z[:,48:]).reshape(-1,1,32,32)
    eps=noise[:,None]
    low=up(pool(eps,32),64)
    return (up(sd,64),pigment,shade,mat,up(pattern,64),eps-low,low-up(pool(eps,16),64))

def compose(layers,params):
    sd,pigment,shade,mat,pattern,hi,mid=layers
    edge,contrast,gain=params
    alpha=(.5+sd*edge).clamp(0,1)
    surface=contrast*mat[:,0:1]*pattern+gain*(mat[:,1:2]*hi+mat[:,2:3]*mid*2)
    color=(pigment+shade+surface).clamp(0,1)
    return 1-alpha*(1-color)

def render(m,z,noise):
    return compose(unpack(m,z,noise),m['params'])

def shuffle(z,noise,seed,style=None):
    rng=t.Generator(device=D).manual_seed(seed)
    parts=[]
    for s in blocks.values():
        ix=t.randperm(len(z),device=D,generator=rng)
        if style is not None:
            ix[style.argsort(stable=True)]=ix[style[ix].argsort(stable=True)]
        parts.append(z[ix,s])
    return t.cat(parts,1),noise[ix]
