"""Fit a shape distribution and local cross-example appearance support per view."""
from parts import Bank
from alloy import raw,paths,extend,distance,solve,FULL,warp,gray,blur
import cv2 as cv,numpy as np,zipfile,json,time
from pathlib import Path
from collections import Counter
cv.setNumThreads(1)
def small(a,n):
    return cv.resize(a,(n,n),interpolation=cv.INTER_AREA)
def fit(lib,view):
    ids=sorted(map(int,view['samples']))
    masks=np.stack([paths(lib.get(k)['outline'])>0 for k in ids])
    a=masks.reshape(len(ids),-1).astype('f')
    b=masks[:,:,::-1].reshape(len(ids),-1).astype('f')
    direct=a@a.T;reverse=a@b.T
    pivot=int((np.maximum(direct,reverse)/(1+a.sum(1)+a.sum(1)[:,None])).sum(1).argmax())
    flips=reverse[pivot]>direct[pivot]
    masks[flips]=masks[flips,:,::-1]
    d=np.stack([distance(m) for m in masks])
    # Truncated signed distances keep small features from being swamped by outliers.
    X=np.stack([small(np.clip(v,-14,14),40).ravel() for v in d]).astype('d')
    avg=X.mean(0);X-=avg
    _,v=np.linalg.eigh(X@X.T)
    A=v[:,-2:][:,::-1].T
    for row in A:
        if row[np.argmax(abs(row))]<0:row*=-1
    codes=A@X/np.sqrt(max(1,len(ids)-1))
    field=np.vstack([avg,codes]).reshape(-1,40,40)
    center=cv.resize(field[0],(192,192),interpolation=cv.INTER_CUBIC)>0
    if center.sum()<100:center=masks[pivot]
    feats=[];supports=[]
    for k,m,flip,sd in zip(ids,masks,flips,d):
        flow=FULL+.92*solve(center,m)
        z=raw(lib,k)
        z=warp(extend(z[:,::-1].copy() if flip else z,m),flow)
        intensity=gray(z)
        fine=np.abs(intensity-blur(intensity,2.3))
        inside=np.clip(.5+warp(sd,flow)/8,0,1)
        # Standardized local brightness, chroma and texture strength.
        y=cv.cvtColor(z,cv.COLOR_BGR2YCrCb)
        y[:,:,0]-=np.median(intensity[center])
        feats.append(small(np.dstack([y,fine]),16)/[58.,35.,35.,14.])
        supports.append(small(inside,16))
    t=np.stack(feats);s=np.stack(supports)
    diff=((t[:,None]-t[None,:])**2).sum(-1)
    keep=1-np.eye(len(ids))[:,:,None,None]
    support=(np.exp(-.5*diff)*s[None]*keep).sum(1)/(1.e-5+(s[None]*keep).sum(1))
    support*=s
    # Store quantized model parameters only. Source pixels live in separate archives.
    head=dict(ids=ids,flip=flips.tolist(),images=[view['samples'][str(i)]['image'] for i in ids],axes=len(A),
              fallback=int(pivot))
    body=np.clip(np.rint(field*7),-127,127).astype('int8').tobytes()
    body+=np.rint(support*255).astype('uint8').tobytes()
    return json.dumps(head,separators=(',',':')).encode()+b'\n'+body,len(set(head['images']))
def main():
    lib=Bank();start=time.monotonic();stats=Counter();counts=Counter()
    with zipfile.ZipFile('models.zip','w') as z:
        for name,views in sorted(lib.db.items()):
            for j,view in enumerate(views):
                data,unique=fit(lib,view)
                counts[len(view['samples'])]+=1
                stats[unique]+=1
                z.writestr(zipfile.ZipInfo(name+'_'+str(j)),data,compress_type=zipfile.ZIP_DEFLATED)
                if len(z.filelist)%200==0:print(len(z.filelist),round(time.monotonic()-start,2),flush=True)
    summary=dict(categories=len(lib.db),views=sum(stats.values()),samples=counts,distinct_images=stats,
                 bytes=Path('models.zip').stat().st_size)
    Path('fit.json').write_text(json.dumps(summary,indent=1)+'\n')
    print('FITTED',summary)
if __name__=='__main__':main()
