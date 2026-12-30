"""Synthesize appearance from two training products selected by silhouette alone."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, binary_erosion
from scipy.spatial.distance import cdist
X,Y=np.meshgrid(np.arange(64),np.arange(64))

def summary(m):
    return m.reshape(len(m),16,4,16,4).mean((2,4)).reshape(len(m),256).astype('f')

def neighbors(train,test,n=12):
    x,y=summary(train),summary(test)
    result=[]
    for i in range(0,len(y),160):
        d=cdist(y[i:i+160],x,'sqeuclidean')
        ids=np.argpartition(d,n,axis=1)[:,:n]
        result.append(np.take_along_axis(ids,np.take_along_axis(d,ids,axis=1).argsort(1),axis=1))
    return np.concatenate(result)

def profile(mask):
    # Horizontal mass rank and smooth vertical bounds of each occupied column.
    mass=mask.sum(0)+.01
    u=(mass.cumsum()-.5*mass)/mass.sum()
    ok=mask.any(0)
    def fill(v):
        return gaussian_filter(np.interp(X[0],X[0,ok],v[ok]),1.15)
    low=fill(mask.argmax(0))
    return u,low,np.maximum(3.,fill(63-mask[::-1].argmax(0))-low)

def warp(source,mask,target,aligned=True):
    inside=binary_erosion(mask)
    if inside.sum()<.35*mask.sum():inside=mask
    loc=distance_transform_edt(~inside,return_distances=False,return_indices=True)
    tex=source[tuple(loc)].astype('f')/255
    if not aligned:return tex
    u,top,h=profile(target)
    v,tg,hg=profile(mask)
    x=np.interp(u,v,X[0])
    y=np.interp(x,X[0],tg)+(Y-top)*np.clip(np.interp(x,X[0],hg)/h,.5,2)
    p=np.array([y,np.broadcast_to(x,Y.shape)])
    mapped=np.stack([map_coordinates(b,p,order=1,mode='nearest') for b in tex.transpose(2,0,1)],axis=2)
    # Restore some high-frequency contrast lost to interpolation.
    return np.clip(mapped+.5*(mapped-gaussian_filter(mapped,(.72,.72,0))),0,1)

def seam(a,b,mask):
    # Minimum-cost top-to-bottom join. Constrain the horizontal range to
    # ensure there is meaningful support for both sources.
    cost=gaussian_filter(np.mean((a-b)**2,2),.8)*mask
    u=profile(mask)[0]
    cost+=.28*(u-.5)**2
    cost[:,(u<.30)|(u>.70)]+=100.
    back=np.empty((64,64),int)
    for i in range(1,64):
        prev=np.pad(cost[i-1],(1,1),constant_values=1000)
        choices=np.stack([prev[:-2]+.012,prev[1:-1],prev[2:]+.012])
        back[i]=choices.argmin(0)-1
        cost[i]+=choices.min(0)
    path=np.zeros(64,int)
    path[-1]=cost[-1].argmin()
    for i in range(63,0,-1):path[i-1]=path[i]+back[i,path[i]]
    return gaussian_filter((X<path[:,None]).astype('f'),.85)

def combine(a,b,mask):
    # Shift the mean of both color fields toward a shared intermediate palette.
    mean_a,mean_b=a[mask].mean(0),b[mask].mean(0)
    delta=(mean_b-mean_a)*.44
    a=np.clip(a+delta,0,1)
    b=np.clip(b-delta,0,1)
    w=seam(a,b,mask)
    out=a*w[:,:,None]+b*(1-w[:,:,None])
    return out,w

def composite(tex,mask,inside=True):
    alpha=gaussian_filter(mask.astype('f'),.58)
    # A symmetric filter bleeds dark foreground onto the white backdrop.
    if inside:alpha*=mask
    return np.rint(255*(1-alpha[:,:,None]*(1-np.clip(tex,0,1)))).astype('uint8')

def pairs(idx,rng):
    return np.array([ids[rng.choice(min(6,len(ids)),2,replace=False)] for ids in idx])

def assemble(rgb,masks,pair,target,aligned=True,inside=True):
    a,b=[warp(rgb[k],masks[k],target,aligned) for k in pair]
    tex,w=combine(a,b,target)
    return composite(tex,target,inside),w,tex

def contact(x,file,scale=2):
    h=len(x)//8
    out=np.concatenate([np.concatenate(batch,axis=1) for batch in np.split(x,h)],axis=0)
    Image.fromarray(out).resize((512*scale,64*h*scale),Image.Resampling.NEAREST).save(file)

def load():
    d=np.load('real.npz')
    split=d['split']
    tr=split<8
    test=split==9
    return d['rgb'],d['mask'],d['classes'],tr,test

def main():
    rgb,masks,labels,tr,test=load()
    src=rgb[tr];mt=masks[tr]
    target=np.unpackbits(np.load('shapes.npz')['bits'],axis=2).astype(bool)
    bank=neighbors(mt,target)
    rng=np.random.default_rng(831)
    pick=pairs(bank,rng)
    gen=[]; frac=[]; textures=[]
    for k,(m,pair) in enumerate(zip(target,pick)):
        out,w,tex=assemble(src,mt,pair,m)
        gen.append(out)
        frac.append(w[m].mean())
        if k<48:
            texs=[tex]
            for _ in range(2):
                pair=rng.choice(bank[k],2,replace=False)
                texs.append(assemble(src,mt,pair,m)[2])
            textures.append(np.rint(np.stack(texs)[:,m]*255).astype('uint8'))
    gen=np.stack(gen)
    contact(gen[:32],'generated.png')
    print('source A percentiles',np.percentile(frac,[0,5,50,95,100]))
    np.savez_compressed('textures.npz',values=np.concatenate(textures,axis=1))
    np.savez('generated.npz',images=gen,fractions=frac,donors=pick)
if __name__=='__main__':main()
