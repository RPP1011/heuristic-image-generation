"""Retrieve compatible training outlines and transfer them by moving least squares."""
import numpy as np,cv2 as cv
import base64,zlib,hashlib
from functools import lru_cache
from bodyfit import N
PAIR=[0,2,1,4,3,6,5,8,7,10,9,12,11]
def describe(xy):
    m=xy.mean(axis=-2,keepdims=True)
    d=np.sqrt(((xy-m)**2).sum(-1).mean(-1,keepdims=True))
    return (xy-m)/np.maximum(.001,d[...,None])
class Bank:
    def __init__(self):
        with np.load('bodies.npz',allow_pickle=False) as z:
            self.ids=z['ids'];self.annotations=z['annotations']
            self.xy=z['xy'];self.masks=z['masks']
        self.desc=describe(self.xy)
    def retrieve(self,xy,exclude):
        a=describe(xy.astype('f'))
        def cost(p):
            dist=((self.desc-p)**2).sum(-1)
            return np.minimum(dist,.95).mean(1)+.15*dist.max(1)
        direct=cost(a)
        flipped=cost(a[PAIR]*np.array([-1,1],'f'))
        joint=np.minimum(direct,flipped)
        used=set(exclude)
        out=[]
        for j in np.argsort(joint,kind='stable'):
            i=int(self.ids[j])
            if i in used:continue
            out.append(dict(row=int(j),image=i,annotation=int(self.annotations[j]),
                mirror=bool(flipped[j]<direct[j]),error=round(float(joint[j]),6)))
            used.add(i)
            if len(out)==5:break
        return out
    def pack(self,item):
        j=item['row']
        return dict(xy=self.xy[j].tolist(),bits=base64.b64encode(zlib.compress(self.masks[j].tobytes())).decode())
@lru_cache(1)
def library():return Bank()
def source(item):
    if 'data' in item:
        d=item['data']
        points=np.array(d['xy'],'f')
        bits=np.frombuffer(zlib.decompress(base64.b64decode(d['bits'])),np.uint8)
    else:
        b=library();j=item['row']
        assert b.annotations[j]==item['annotation']
        points=b.xy[j];bits=b.masks[j]
    mask=np.unpackbits(bits).reshape(N,N)
    if item['mirror']:
        points=points[PAIR].copy();points[:,0]=N-1-points[:,0]
        mask=mask[:,::-1].copy()
    return points,mask
def anchors(x):
    neck=x[1:3].mean(0);pelvis=x[7:9].mean(0)
    base=np.vstack((x,neck,pelvis,(neck+pelvis)/2))
    extra=np.array([(x[a]+x[b])*.5 for a,b in [(1,3),(2,4),(3,5),(4,6),(7,9),(8,10),(9,11),(10,12)]])
    return np.vstack((base,extra)).astype('f')
def transfer(target,cases,n):
    # Inverse similarity maps, regularized toward a global scale. Interpolate
    # displacement on a coarse grid so runtime is independent of output size.
    p=anchors(target)
    grid=np.linspace(0,n-1,68,dtype='f')
    g=np.stack(np.meshgrid(grid,grid),axis=2).reshape(-1,2)
    w=1/(np.sum((g[:,None]-p[None])**2,axis=2)+(n*.026)**2)**1.5
    w/=w.sum(1,keepdims=True)
    pc=w@p
    a,b=(g-pc).T
    var=np.maximum(.01,w@np.sum(p*p,axis=1)-np.sum(pc*pc,axis=1))
    ridge=(n*.052)**2
    result=[]
    for row in cases:
        xy,mask=source(row);q=anchors(xy)
        scale=np.linalg.norm(q-q.mean(0))/max(1.,np.linalg.norm(p-p.mean(0)))
        qc=w@q
        dot=w@(p*q).sum(1)-(pc*qc).sum(1)
        cross=w@(p[:,0]*q[:,1]-p[:,1]*q[:,0])-(pc[:,0]*qc[:,1]-pc[:,1]*qc[:,0])
        u=np.clip((dot+ridge*scale)/(var+ridge),.58*scale,1.5*scale)
        v=np.clip(cross/(var+ridge),-.72*scale,.72*scale)
        loc=qc+np.column_stack([a*u-b*v,a*v+b*u])
        dense=cv.resize((loc-g*scale).reshape(68,68,2),(n,n),interpolation=cv.INTER_CUBIC)
        dense+=np.stack(np.meshgrid(np.arange(n,dtype='f')*scale,np.arange(n,dtype='f')*scale),axis=2)
        distance=cv.distanceTransform(mask,cv.DIST_L2,5)-cv.distanceTransform(1-mask,cv.DIST_L2,5)
        result.append(cv.remap(distance,dense,None,cv.INTER_LINEAR,borderValue=-10)/scale)
    return np.array(result)
def combine(fields,rig,cases):
    # The template regularizes discontinuities and keeps wrists connected.
    error=np.array([c['error'] for c in cases])
    w=np.exp(-10*(error-error.min()))
    w=w/w.sum()
    limit=4.+.058*len(rig)
    sdf=np.tensordot(w,np.clip(fields,-limit,limit),axes=1)
    trust=.86/(1+2.0*error.min())
    value=rig*(1-trust)+sdf*trust
    return np.maximum(rig-1.75*len(rig)/192.,np.minimum(rig+.024*len(rig),value)).astype('f')
