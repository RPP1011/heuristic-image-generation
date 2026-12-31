"""Fit connected, low-disagreement cuts in the learned ordinal fields."""
import base64,gzip,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
N=128
X=np.arange(N)
BASE='d49c6a055f6432d01e7611c7b179a4e937a13354d709ad0c4a9af7e6490e4229'
def studio():
    with zipfile.ZipFile('../clarity/clarity.zip') as z:
        s=z.read('clarity.html')
    assert hashlib.sha256(s).hexdigest()==BASE
    return s.decode()

def ranks():return json.loads(studio().split('bank.ranks=',1)[1].split(';',1)[0])
def decode(w):return np.stack([np.frombuffer(base64.b64decode(p['field']),np.uint8).reshape(N,N) for p in w])
def encode(a):return base64.b64encode(a.astype(np.uint8).tobytes()).decode()

def seam(a,b,center):
    # Index x is the first column taken from B. Orient before calling.
    lo,hi=center-18,center+18
    r=slice(lo,hi+1)
    def smooth(c):
        return cv2.GaussianBlur(c.astype(np.float32),(5,5),1.2)
    overlap=(a>0)&(b>0)
    diff=np.abs(a.astype(float)-b)/255
    jump=np.abs(a[:,lo-1:hi].astype(float)-b[:,r])/255
    # Match both occupancy and texture over a local neighborhood, also penalize
    # discontinuities on the exact side of the path we will sample.
    cost=smooth(2.6*((a>0)^(b>0))+diff*overlap)[:,r]
    cost+=.8*jump+2*((a[:,lo-1:hi]>0)^(b[:,r]>0))
    cost+=.24*((X[r]-center)/18)**2
    prev=cost[0]
    back=np.zeros(cost.shape,np.int32)
    for y in range(1,N):
        t=np.pad(prev,1,constant_values=np.inf)
        choices=np.array([prev,t[:-2]+.095,t[2:]+.095])
        k=choices.argmin(0)
        back[y]=(k==2).astype(int)-(k==1)
        prev=choices.min(0)+cost[y]
    z=prev.argmin()
    score=float(prev[z]/N)
    path=np.empty(N,int)
    for y in range(N-1,-1,-1):
        path[y]=lo+z
        z+=back[y,z]
    return path,score

def join(fields,order,axis,paths):
    ids=np.zeros((N,N),int)
    for path in paths:ids+=X[None,:]>=path[:,None]
    ids=np.array(order)[ids.T if axis else ids]
    result=fields[ids,X[:,None],X]
    return result,ids

def shares(f,ids):
    cnt=np.bincount(ids[f>0],minlength=3)
    return cnt/cnt.sum()
def fragmentation(f):
    n,_,stats,_=cv2.connectedComponentsWithStats((f>0).astype('uint8'))
    sizes=stats[1:,-1]
    return 1-sizes.max()/sizes.sum()

def straight(fields,order,axis,target):
    a,b=fields[list(order)]>0
    if axis:a,b=a.T,b.T
    left=a.sum(0).cumsum()[:-1]
    right=b.sum()-b.sum(0).cumsum()[:-1]
    k=np.abs(left/(left+right)-target).argmin()+1
    return [np.full(N,k)]

def pack(order,axis,paths,share):
    return dict(order=order,axis=axis,paths=[encode(p) for p in paths],share=share.round(6).tolist())

def fit(fields,i,num):
    best=None
    centers=[64] if num==2 else [43,85]
    for j in range(3):
        if j==i:continue
        order=[i,j] if num==2 else [i,j,3-i-j]
        for axis in range(2):
            vs=fields.transpose(0,2,1) if axis else fields
            cuts=[seam(vs[a],vs[b],c) for a,b,c in zip(order,order[1:],centers)]
            paths=[p for p,_ in cuts]
            f,ids=join(fields,order,axis,paths)
            share=shares(f,ids)
            imbalance=np.abs(share[order]-1/num).max()
            score=sum(s for _,s in cuts)/len(cuts)+4*fragmentation(f)+1.4*imbalance
            score+=25*max(0,imbalance-(.20 if num==2 else .17))
            if best is None or score<best[0]:best=(score,order,axis,paths,share)
    _,order,axis,paths,share=best
    result=pack(order,axis,paths,share)
    if num==3:return result
    paths=straight(fields,order,axis,share[i])
    return result,pack(order,axis,paths,shares(*join(fields,order,axis,paths)))

def main():
    bank={}
    for name,views in ranks().items():
        bank[name]=[]
        for view in views:
            fields=decode(view)
            batch=[]
            for i in range(3):
                two,line=fit(fields,i,2)
                batch.append(dict(splice=two,straight=line,triple=fit(fields,i,3)))
            bank[name].append(batch)
        print(name,flush=True)
    assert sum(len(x) for x in bank.values())==112
    raw=json.dumps(bank,sort_keys=True,separators=(',',':')).encode()
    Path('cuts.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    print(hashlib.sha256(raw).hexdigest())
if __name__=='__main__':main()
