"""Find dense recurrences of one anonymous part and learn unordered spatial modes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import time,json,argparse
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
from round5.context import run as bank
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
START=time.monotonic()
SPLITS=('train','name','cars','bikes')
KEY=104
T=12

def log(*args):
    print(round(time.monotonic()-START,1),*args,flush=True)

@lru_cache(None)
def state():
    return bank.load()

@lru_cache(None)
def manifest():
    return json.loads(Path('round5/manifest.json').read_text())

def queries(split):
    with np.load('round5/context/'+split+'.npz') as f:
        ids,scores=f['ids'],f['scores']
    b=np.load('round5/work/'+split+'_boxes.npy')
    idx=np.flatnonzero(ids==KEY)
    idx=idx[np.argsort(-scores[idx],kind='stable')]
    _,first=np.unique(b[idx,0],return_index=True)
    j=idx[np.sort(first)]
    return b[j],scores[j]

def scales():
    side=queries('train')[0][:,3]
    return np.unique(2*np.rint(np.geomspace(side.min(),side.max(),17)/2).astype(int))

def read(split,photo):
    path=Path('photos')/(str(manifest()[split][photo])+'.jpg')
    if not path.is_file():raise FileNotFoundError(path)
    a=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    if a is None:raise ValueError(str(path))
    return a

def crop(a,box,n=40):
    x,y,s=map(int,box)
    r=s//2
    h,w=a.shape
    b=a[max(0,y-r):min(h,y+r),max(0,x-r):min(w,x+r)]
    if b.shape!=(s,s):
        b=cv2.copyMakeBorder(b,max(0,r-y),max(0,y+r-h),max(0,r-x),
                             max(0,x+r-w),cv2.BORDER_REFLECT_101)
    return cv2.resize(b,(n,n),interpolation=cv2.INTER_AREA if s>n else cv2.INTER_CUBIC)

def dense(a,anchor,side_grid):
    # Every location at each pyramid level participates in the correlation map.
    h,w=a.shape
    x0,y0,s0=map(int,anchor)
    q=crop(a,anchor,T)
    if q.std()<1.e-6:return []
    out=[]
    for s in side_grid:
        s=int(s)
        if s>min(h,w):continue
        f=T/s
        small=cv2.resize(a,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
        m=cv2.matchTemplate(small,q,cv2.TM_CCOEFF_NORMED)
        # Exclude the query region at every scale. Each peak suppresses nearby shifts.
        cv2.circle(m,(round(f*x0-T/2),round(f*y0-T/2)),int(np.ceil((s0+s)*f/2)),-2.,-1)
        count=0
        for _ in range(7):
            _,v,_,(x,y)=cv2.minMaxLoc(m)
            if v<=0:break
            cv2.circle(m,(x,y),T//2,-2.,-1)
            x=int(np.clip(round((x+T/2)/f),s//2,w-s//2))
            y=int(np.clip(round((y+T/2)/f),s//2,h-s//2))
            if (x-x0)**2+(y-y0)**2<((s0+s)/2)**2:continue
            out.append((x,y,s))
            count+=1
            if count==3:break
    return out

def measure(a,boxes):
    patches=np.stack([crop(a,b) for b in boxes])
    st=state()
    z=bank.transform(st,bank.features(patches))
    u=patches.astype('f').reshape(len(boxes),-1)
    u=bank.unit(u-u.mean(1,keepdims=True))
    grad=z@z.T
    gray=u@u.T
    sim=.55*gray+.45*grad
    return z@st['bank'][KEY],sim,grad[0],gray[0],(z@st['bank'].T).argmax(1)

def shortlist(a,anchor,strength,side_grid):
    hits=dense(a,anchor,side_grid)
    if not hits:return []
    boxes=np.asarray([anchor,*hits],float)
    q,sim,grad,gray,winning=measure(a,boxes)
    # Compare each B's similarity to A versus its strongest spatially distinct rival.
    d2=np.square(boxes[:,None,:2]-boxes[None,:,:2]).sum(2)
    distinct=d2>=np.square((boxes[:,None,2]+boxes[None,:,2])/2)
    distinct[:,0]=False
    distinct[0,:]=False
    rivals=np.where(distinct,sim,-1.)
    reverse=sim[0]-rivals.max(1)
    forward=sim[0]-np.where(distinct,sim[0][None,:],-1.).max(1)
    margin=np.clip(np.minimum(reverse,forward),-.2,.2)
    score=.37*strength+.24*q+.39*sim[0]+.18*margin
    selected=[]
    for j in 1+np.argsort(-score[1:]):
        if not all(distinct[j,k] for k in selected):continue
        selected.append(j)
        if len(selected)==3:break
    return [[*boxes[0],*boxes[j],score[j],strength,q[j],grad[j],gray[j],
             reverse[j],forward[j],winning[j]] for j in selected]

def collect(split,grid):
    boxes,values=queries(split)
    rows=[]
    for n,((photo,*anchor),strength) in enumerate(zip(boxes,values)):
        matches=shortlist(read(split,photo),anchor,strength,grid)
        for row in matches:rows.append([photo,*row])
        if n%100==0:log(split,n,len(boxes))
    v=np.asarray(rows,dtype=float).reshape(-1,15)
    np.save(ROOT/(split+'_pool.npy'),v)
    log('candidates',split,len(v))
    return v

def geometry(rows):
    delta=rows[:,4:6]-rows[:,1:3]
    dist=np.linalg.norm(delta,axis=1)
    sa,sb=rows[:,3],rows[:,6]
    return np.column_stack((delta/dist[:,None],np.log(dist/np.sqrt(sa*sb)),np.log(sb/sa)))

def reverse(x):
    return x*np.array([-1.,-1.,1.,-1.])

def sq(a,b):
    return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*(a@b.T),0.)

def distance(a,b):
    return np.minimum(sq(a,b),sq(a,reverse(b)))

def fit(train):
    # A single vote per photograph. Give reliable appearance matches more weight.
    order=np.argsort(-train[:,7])
    _,first=np.unique(train[order,0],return_index=True)
    rows=train[order[np.sort(first)]]
    u=geometry(rows)
    n=len(u)
    w=(1-np.arange(n)/n)**4
    # Median distance to eighth neighbor among the most reliable third.
    reference=u[:max(10,n//3)]
    ds=distance(reference,reference)
    bw=np.sqrt(np.median(np.partition(ds,8,axis=1)[:,8]))
    samples=np.concatenate((u,reverse(u)))
    weights=np.tile(w,2)
    centers=reference.copy()
    for _ in range(32):
        wm=np.exp(-.5*sq(centers,samples)/bw**2)*weights[None,:]
        new=wm@samples/wm.sum(1,keepdims=True)
        new[:,:2]/=np.linalg.norm(new[:,:2],axis=1,keepdims=True)
        if np.max(abs(new-centers))<1.e-5:
            centers=new
            break
        centers=new
    density=np.exp(-.5*distance(centers,u)/bw**2)@w
    keep=[]
    for j in np.argsort(-density):
        if density[j]<.20*density.max():break
        if keep and distance(centers[[j]],centers[keep]).min()<(2.*bw)**2:continue
        keep.append(j)
        if len(keep)==4:break
    log('training pairs',n,'bandwidth',bw,'peaks',density[keep],'modes',centers[keep])
    return dict(centers=centers[keep],bandwidth=np.array(bw),
                peak_weight=density[keep],quality_sd=np.array(rows[:,7].std()),grid=scales())

def rank(model,pool):
    # Likelihood of a nearby spatial mode is independent of which endpoint was the query.
    d2=distance(geometry(pool),model['centers'])/model['bandwidth']**2
    quality=pool[:,7]/model['quality_sd']
    # Fixed width output with an explicit mask via -1 padding.
    pairs=np.full((d2.shape[1],40,7),-1,dtype=np.int32)
    diagnostics=np.full((d2.shape[1],40,4),-1.,dtype=np.float64)
    for mode in range(len(pairs)):
        score=quality-.5*d2[:,mode]
        chosen=set()
        for j in np.argsort(-score,kind='stable'):
            if d2[j,mode]>9.:continue
            p=int(pool[j,0])
            if p in chosen:continue
            m=len(chosen)
            pairs[mode,m]=pool[j,:7]
            diagnostics[mode,m]=[j,score[j],pool[j,7],np.sqrt(d2[j,mode])]
            chosen.add(p)
            if len(chosen)==40:break
    return pairs,diagnostics

def run(reuse=False):
    def get(split,grid):
        path=ROOT/(split+'_pool.npy')
        if reuse and path.exists():return np.load(path)
        return collect(split,grid)
    train=get('train',scales())
    model=fit(train)
    np.savez(ROOT/'modes.npz',**model)
    pairs,diagnostics={},{}
    for split in SPLITS:
        pool=train if split=='train' else get(split,model['grid'])
        pairs[split],diagnostics[split]=rank(model,pool)
        log(split,(pairs[split][:,:,0]>=0).sum(1))
    np.savez(ROOT/'ranking.npz',**diagnostics)
    np.savez(ROOT/'pairs.npz',**pairs)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse',action='store_true')
    args=parser.parse_args()
    run(args.reuse)
