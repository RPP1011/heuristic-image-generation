"""Learn signed shape, color and hierarchical variations from registered COCO/LVIS cohorts."""
from parts import Bank
from alloy import raw,paths,extend,distance,solve,FULL,warp
import cv2 as cv,numpy as np,zipfile,json,time
from pathlib import Path
cv.setNumThreads(1)
S=48
def observations(lib,ids):
    masks=np.stack([paths(lib.get(k)['outline'])>0 for k in ids])
    # Pick a consistent left/right orientation by aggregate overlap, then discard the pivot.
    a=masks.reshape(len(ids),-1).astype('f')
    b=masks[:,:,::-1].reshape(len(ids),-1).astype('f')
    direct=a@a.T;reverse=a@b.T
    i=int((np.maximum(direct,reverse)/(1+a.sum(1)+a.sum(1)[:,None])).sum(1).argmax())
    flips=reverse[i]>direct[i]
    masks[flips]=masks[flips,:,::-1]
    dist=np.stack([distance(m) for m in masks])
    center=np.clip(dist,-10,10).mean(0)>0
    if center.sum()<80:center=masks[i]
    values=[]
    for k,m,d,flip in zip(ids,masks,dist,flips):
        f=FULL+.80*solve(center,m)
        z=raw(lib,k)
        z=warp(extend(z[:,::-1].copy() if flip else z,m),f)
        sd=cv.remap(d,f,None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=-8)
        # All four fields have roughly comparable scale for estimating joint covariance.
        y=cv.cvtColor(z,cv.COLOR_BGR2YCrCb)
        y[:,:,0]-=128
        v=np.dstack([np.clip(sd,-16,16)*5,y])
        values.append(cv.resize(v,(S,S),interpolation=cv.INTER_AREA))
    return np.stack(values).astype('d'),flips.tolist()

def principal(g):
    e,v=np.linalg.eigh(g)
    a=v[:,-1]
    return float(e[-1]),a if a[abs(a).argmax()]>=0 else -a

def children(cov,box):
    x,y,w,h=box
    v=cov[y:y+h,x:x+w]
    best=None
    for axis,n in enumerate((w,h)):
        profile=v.sum(axis).cumsum(0)
        for k in range((n+2)//3,n*2//3+1,2):
            left=profile[k-1];right=profile[-1]-left
            val=sum(principal(a)[0] for a in (left,right))
            if best is None or val>best[0]:
                best=(val,[(x,y,k,h),(x+k,y,w-k,h)] if axis==0 else [(x,y,w,k),(x,y+k,w,h-k)])
    return best[1]

def covariances(z,mean):
    # Ignore extended color far outside the average outline.
    v=z.copy()
    v[:,:,:,1:]*=np.clip((mean[:,:,0:1]+25)/45,0,1)
    return np.einsum('ihwc,jhwc->hwij',v,v)

def fit(lib,view):
    ids=sorted(map(int,view['samples']))
    v,flip=observations(lib,ids)
    n=len(ids);avg=v.mean(0)
    rows=[];rawbytes=bytearray()
    def record(value,box,level):
        x,y,w,h=box
        # Store only the part and a small blending margin.
        l=max(0,x-3);r=min(S,x+w+3);t=max(0,y-3);b=min(S,y+h+3)
        img=value[t:b,l:r]
        a=np.clip(np.rint(img),-127,127).astype('int8')
        rows.append([level,box,[l,t,r,b],len(rawbytes)])
        rawbytes.extend(a.tobytes())
    full=(0,0,S,S)
    record(avg,full,'mean')
    v-=avg
    if n>=3:
        g=covariances(v,avg).sum((0,1))
        _,axis=principal(g)
        root=(v*axis[:,None,None,None]).sum(0)
        record(root/np.sqrt(n-1),full,'root')
        v-=axis[:,None,None,None]*root
    if n>=5:
        cov=covariances(v,avg)
        for pair in children(cov,full):
            for box in children(cov,pair):
                x,y,w,h=box
                _,axis=principal(cov[y:y+h,x:x+w].sum((0,1)))
                record((v*axis[:,None,None,None]).sum(0)/np.sqrt(n-1),box,'part')
    samples=[view['samples'][str(i)] for i in ids]
    info=dict(ids=ids,flip=flip,rows=rows,images=[r['image'] for r in samples],
              ratio=round(float(np.exp(np.mean(np.log([r['ratio'] for r in samples])))),6),
              rms=np.array([lib.get(i)['rms'] for i in ids]).mean(0).round(5).tolist())
    return json.dumps(info,separators=(',',':')).encode()+b'\n'+rawbytes

def main():
    lib=Bank()
    def add(name,data):
        z.writestr(zipfile.ZipInfo(name),data,compress_type=zipfile.ZIP_DEFLATED)
    start=time.monotonic();count=0
    with zipfile.ZipFile('trees.zip','w') as z:
        for name,views in sorted(lib.db.items()):
            for j,view in enumerate(views):
                add(name+'_'+str(j),fit(lib,view))
                count+=1
                if count%100==0:print(count,round(time.monotonic()-start,2),flush=True)
        for k,d in [('groups',lib.db),('planner',lib.planner)]:
            add(k+'.json',json.dumps(d,separators=(',',':')).encode())
    print('FITTED',count,Path('trees.zip').stat().st_size)
if __name__=='__main__':main()
