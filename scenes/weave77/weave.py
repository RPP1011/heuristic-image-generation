"""Learned view geometry and minimum-cost texture boundaries."""
from functools import lru_cache
from itertools import permutations
import numpy as np,cv2 as cv,zipfile,json,base64
from alloy import Alloy,raw,paths,solve,distance,extend,FULL,warp,gray,blur,N
METHODS=['joint','anchor','pool','bands','seam','weave']
@lru_cache(1)
def models():return zipfile.ZipFile('models.zip')

def unpack(data):
    h,b=data.split(b'\n',1)
    spec=json.loads(h);n=len(spec['ids']);r=spec['axes']+1
    fields=np.frombuffer(b,'int8',count=r*1600).reshape(r,40,40).astype('f')/7
    support=np.frombuffer(b,'uint8',offset=r*1600).reshape(n,16,16).astype('f')/255
    return spec,fields,support

def parameters(lib,key):
    return unpack(base64.b64decode(lib.p['views'][key]) if hasattr(lib,'p') else models().read(key))

def recipe(lib,q,method):
    key=q['kind']+'_'+str(q['view'])
    h,d,s=parameters(lib,key)
    choices=list(map(int,h['ids']))
    a,b=[choices.index(k) for k in q['donors']]
    rng=np.random.default_rng(q['grain_seed']+77011)
    reverse=bool(h['flip'][a])
    # Preserve the text-ranked donor. Prefer additional independent image IDs.
    pick=[b]
    for i in [a]+list(map(int,rng.permutation(len(choices)))):
        if h['images'][i] in [h['images'][j] for j in pick]:continue
        pick.append(i)
        if len(pick)==3:break
    return dict(key=key,method=method,indices=pick,ids=[choices[i] for i in pick],
        images=[h['images'][i] for i in pick],reverse=reverse,
        coeff=np.clip(.82*rng.normal(size=h['axes']),-1.5,1.5).round(5).tolist(),
        axis=int(rng.integers(2)),penalty=1.)

def target(lib,q):
    op=q['quilt']
    h,d,s=parameters(lib,op['key'])
    values=d[0].copy()
    for coef,axis in zip(op['coeff'],d[1:]):values+=coef*axis
    def raster(z):return cv.resize(z,(N,N),interpolation=cv.INTER_CUBIC)>0
    mask=raster(values)
    if mask.sum()<180:mask=raster(d[0])
    if mask.sum()<180:
        f=cv.resize(values,(N,N))
        mask=f>=np.partition(f.ravel(),-200)[-200]
    n,lab,stats,_=cv.connectedComponentsWithStats(mask.astype('uint8'))
    keep=stats[:,4]>=min(stats[1:,4].max(),mask.sum()*.003)
    keep[0]=False;mask=keep[lab]
    if op['reverse']:mask=mask[:,::-1].copy()
    return h,s,mask

def registered(lib,q):
    op=q['quilt']
    spec,prior,m=target(lib,q)
    tiles=[];agreement=[]
    for i in op['indices']:
        key=spec['ids'][i];r=raw(lib,key)
        source=paths(lib.get(key)['outline'])>0
        if spec['flip'][i]!=op['reverse']:r=r[:,::-1].copy();source=source[:,::-1].copy()
        field=FULL+solve(m,source)
        tiles.append(warp(extend(r,source),field))
        a=prior[i][:,::-1] if op['reverse'] else prior[i]
        valid=np.clip(.5+warp(distance(source),field)/9,0,1)
        agreement.append(.52*cv.resize(a,(N,N))+.48*valid)
    return np.stack(tiles),m,np.stack(agreement)

def traverse(cost):
    # Dynamic programming on an 8-connected directed grid, one column per row.
    best=cost[0];parents=np.zeros(cost.shape,dtype='int8')
    for i in range(1,len(cost)):
        v=np.pad(best,1,constant_values=1e8)
        opts=np.stack([v[:-2]+.08,v[1:-1],v[2:]+.08])
        parents[i]=opts.argmin(0)-1
        best=cost[i]+opts.min(0)
    line=np.empty(len(cost),int);line[-1]=int(best.argmin())
    for i in range(len(cost)-1,0,-1):line[i-1]=line[i]+parents[i,line[i]]
    return line

def assign(tiles,mask,reliability,op):
    n=len(tiles)
    # Cut parallel to the short dimension when the silhouette is elongated.
    y,x=np.where(mask)
    horizontal=op['axis']==1 if .77<x.std()/max(1,y.std())<1.3 else y.std()>x.std()
    if horizontal:
        mask=mask.T
        tiles=tiles.swapaxes(1,2);reliability=reliability.swapaxes(1,2)
    mass=mask.sum(0).cumsum()/mask.sum()
    cuts=np.array([np.searchsorted(mass,k/n) for k in range(1,n)],int)
    # Select a balanced assignment with strong support in each zone.
    zones=np.split(np.arange(N),cuts)
    score=np.zeros((n,n))
    for j,z in enumerate(zones):
        if not len(z):continue
        a=mask[:,z]
        score[j]=(reliability[:,:,z]*a).sum((1,2))/max(1,a.sum())
    order=max(permutations(range(n)),key=lambda t:sum(score[j,i] for j,i in enumerate(t)))
    order=op.get('order',list(order))
    assert sorted(order)==list(range(n))
    lab=np.zeros_like(mask,dtype='int32')
    lines=[];col=np.arange(N)
    for j,cut in enumerate(cuts):
        a,b=order[j:j+2]
        left,right=tiles[a],tiles[b]
        err=blur(np.abs(left-right).mean(2),1.3)/56
        # Crossing a strong edge costs more than crossing flat material.
        for pic in (left,right):
            v=gray(pic);err+=.038*blur(np.abs(v-blur(v,1.6)),1.4)
        # Each boundary moves only inside its own mass interval.
        mid=(j+1)/n
        prior=(reliability[b]-reliability[a])*mask
        unary=prior.cumsum(1)/18
        cost=mask*err+.24*((col-cut)/16)**2+op['penalty']*unary
        cost[:,abs(mass-mid)>.24/n]+=1e5
        lo=max(0,int(cut)-28);hi=min(N,int(cut)+29)
        line=traverse(cost[:,lo:hi])+lo if op['method']!='bands' else np.full(N,cut)
        lab+=col[None,:]>=line[:,None];lines.append(line.tolist())
    labels=np.asarray(order,dtype=np.uint8)[lab]
    return labels.T.copy() if horizontal else labels,dict(order=order,horizontal=bool(horizontal),lines=lines)

def reconstruct(tiles,mask,prior,op):
    method=op['method'];n=len(tiles)
    if method in ('anchor','pool') or n==1:
        weights=np.ones((n,N,N),'f')/n if method=='pool' else np.zeros((n,N,N),'f')
        if method!='pool':weights[0]=1
        out=(tiles*weights[:,:,:,None]).sum(0)
        return out,weights,{}
    labels,trace=assign(tiles,mask,prior,op)
    weights=np.stack([blur((labels==i).astype('f'),1.45) for i in range(n)])
    weights/=np.maximum(.0001,weights.sum(0))
    out=(tiles*weights[:,:,:,None]).sum(0)
    if method=='weave':
        # Multiresolution spline. Widen only low-frequency transitions.
        prev=tiles;out=np.zeros_like(out)
        for sigma in (2.,6.,15.):
            band=np.stack([blur(t,sigma) for t in tiles])
            level=np.stack([blur(w,sigma*.68) for w in weights])
            out+=((prev-band)*level[:,:,:,None]).sum(0)
            prev=band
        level=np.stack([blur(w,21.) for w in weights])
        out+=(prev*level[:,:,:,None]).sum(0)
    return np.clip(out,0,255).astype('f'),weights,trace

def form(lib,q):
    tiles,m,prior=registered(lib,q)
    pic,w,trace=reconstruct(tiles,m,prior,q['quilt'])
    q['coverage']=w[:,m].mean(1).round(6).tolist()
    q['sequence']=trace.get('order',[])
    return pic,m,q['fusion']['shape']

class Weave(Alloy):
    def __init__(self,method='weave'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('joint')
        self.method77=method
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method77']=self.method77
        if self.method77!='joint':
            for q in p['layers']:
                if 'figure' not in q:q['quilt']=recipe(self.lib,q,self.method77)
        return p
def engine(m):return Weave(m)
