"""Learn balanced cuts from silhouettes and calibrate shape descriptors. No appearance data."""
import itertools,json,zipfile
from pathlib import Path
from functools import lru_cache
from relief import Library,paths,N,X,Y
from mathops import distance
from plan import sha
import numpy as np
import cv2 as cv

# Normal directions are fixed. Split location and direction are fitted per instance.
AXES=[(1,0),(0,1),(1,1),(1,-1),(2,1),(2,-1),(1,2),(1,-2)]
COORDS=np.stack([(X*a+Y*b).astype('i')+400 for a,b in AXES])
PERMS=np.array(list(itertools.permutations(range(4))))

def choose(flat):
    n=len(flat)
    best=None
    ids=np.unravel_index(flat,(N,N))
    for j,(a,b) in enumerate(AXES):
        hist=np.bincount(COORDS[j][ids],minlength=1024)
        mass=hist.cumsum()/n
        # Five-pixel strip occupancy penalizes cuts through thick interiors.
        h=int(round(2.3*np.hypot(a,b)))
        density=np.convolve(hist,np.ones(2*h+1),'same')/(2*h+1)*np.hypot(a,b)
        val=density/np.sqrt(n)+10*(mass-.5)**2
        val[(mass<.35)|(mass>.65)| (hist==0)]=1.e6
        k=int(np.argmin(val))
        if val[k]<1.e6 and (best is None or val[k]<best[0]):best=(val[k],j,k)
    if best is None:raise ValueError(n)
    return list(best[1:])

def partition(mask,rules=None):
    parts=np.full(mask.shape,-1,'i')
    cuts=[];leaves=[]
    def visit(flat,depth):
        if depth==2:
            parts.flat[flat]=len(leaves);leaves.append(flat);return
        j,k=choose(flat) if rules is None else rules[len(cuts)]
        cuts.append([j,k])
        left=COORDS[j].ravel()[flat]<=k
        visit(flat[left],depth+1);visit(flat[~left],depth+1)
    visit(np.flatnonzero(mask),0)
    return parts,cuts

def describe(mask,parts):
    thick=distance(mask)
    out=[]
    for j in range(4):
        y,x=np.nonzero(parts==j)
        dx,dy=np.ptp(x)+1,np.ptp(y)+1
        # Profile samples are local to the component's enclosing box.
        u=(x-x.min()+.5)/dx;v=(y-y.min()+.5)/dy
        hist=np.bincount((v*3).astype('i')*3+(u*3).astype('i'),minlength=9)/len(x)
        row=[(x.mean()+.5)/N,(y.mean()+.5)/N,len(x)/mask.sum(),np.log(dx/dy),len(x)/(dx*dy),
             np.mean(thick[y,x])/N,*hist]
        out.append(np.round(row,5).tolist())
    return np.array(out)

def attributes(u,v,scale):
    # Absolute distances in the six scalar descriptors and the local occupancy profile.
    x=np.abs((u[:,None,:]-v[None,:,:])/scale)
    q=np.concatenate([x[:,:,:6],x[:,:,6:].mean(2,keepdims=True)],axis=2)
    return np.concatenate([q,q*q],axis=2)

def choose_by_cost(cost):
    values=cost[np.arange(4),PERMS]
    return int(np.argmin(values.sum(axis=1)))

def predict(u,v,scale,weights):
    return PERMS[choose_by_cost(attributes(u,v,scale)@weights)].tolist()

def vectors(lib,key):
    mask=paths(lib.get(key)['outline'])
    seg,cuts=partition(mask)
    return dict(cuts=cuts,features=describe(mask,seg).tolist())

def assign(u,v,scale):
    # Standardize by the across-object spread. A histogram is one feature family.
    w=np.array([1,1,.4,.5,.25,.3]+[.07]*9)
    cost=np.sum(((u[:,None]-v[None,:])/scale)**2*w,axis=2)
    errors=cost[np.arange(4),PERMS].sum(axis=1)
    return PERMS[errors.argmin()].tolist(),round(float(errors.min()),5)

def main():
    lib=Library()
    ids=sorted({int(k) for views in lib.db.values() for row in views for k in row['samples']})
    rows={}
    for i,k in enumerate(ids):
        rows[str(k)]=vectors(lib,k)
        if i%500==0:print(i,flush=True)
    x=np.vstack([r['features'] for r in rows.values()])
    scale=np.maximum(np.std(x,axis=0),.01).round(6).tolist()
    with zipfile.ZipFile('parts.zip','w') as z:
        payload=json.dumps(dict(rows=rows,scale=scale),separators=(',',':')).encode()
        z.writestr(zipfile.ZipInfo('parts.json',date_time=(2020,1,1,0,0,0)),payload,compress_type=zipfile.ZIP_DEFLATED)
    print(len(rows),len(x),len(payload),sha(Path('parts.zip').read_bytes()),'FITTED')
if __name__=='__main__':main()