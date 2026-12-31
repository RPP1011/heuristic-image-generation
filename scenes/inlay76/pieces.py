"""Standalone, image-free decoder for ordered lists of placed parts."""
from functools import lru_cache
import json,zipfile,cv2 as cv,numpy as np
cv.setNumThreads(1)
N=144
@lru_cache(1)
def shapes():return zipfile.ZipFile('inlay.zip')
@lru_cache(1)
def programs():return json.loads(shapes().read('programs.json'))
@lru_cache(1)
def families():return json.loads(shapes().read('families.json'))
@lru_cache(5)
def dictionary(group):
    base=np.frombuffer(shapes().read(group+'.bin'),np.uint8).reshape(128,24,24).astype('f')/255
    return np.concatenate([np.rot90(t,r,axes=(1,2)) for t in [base,base[:,:,::-1]] for r in range(4)])

def mix(label,first,other,amount):
    """Match regions across two designs. Retain unreliable or unmatched parts as-is."""
    a=np.array(programs()[label][first],dtype='f')
    b=np.array(programs()[label][other],dtype='f')
    def feat(t):
        xy=(t[:,:2]+.5*t[:,2:4])/N
        extent=np.log(t[:,2:4])/5
        return np.hstack([xy,extent*.58,t[:,4:7]/650])
    u,v=feat(a),feat(b)
    def costs(v):return ((u[:,None,:]-v[None,:,:])**2).sum(2)
    c=costs(v)
    v[:,0]=1-v[:,0]
    reverse=costs(v)
    reflected=bool(reverse.min(1).mean()<c.min(1).mean())
    if reflected:
        b[:,0]=N-b[:,0]-b[:,2];c=reverse
    pairs=[];seen=set();taken=set()
    for idx in np.argsort(c.ravel(),kind='stable'):
        i,j=map(int,divmod(idx,len(b)))
        if c[i,j]>.078:break
        if i in seen or j in taken:continue
        seen.add(i);taken.add(j)
        weight=float(amount*(1-c[i,j]/.1))
        A=a[i];B=b[j]
        # Partially move the center and extent toward the corresponding part.
        A[:4]+=weight*np.clip(B[:4]-A[:4],-9,9)
        A[4:7]+=weight*(B[4:7]-A[4:7])
        # Use the oriented secondary shape as an additional soft mask.
        pairs.append([i,j,round(weight,5)])
    return a.round(4).tolist(),pairs,reflected

def compile_object(label,variant,seed):
    r=np.random.default_rng(seed)
    names=list(programs()[label])
    r.shuffle(names)
    front=names[0];other=names[-1]
    amount=float(r.uniform(.27,.58)) if variant=='cross' else 0.
    parts,pairs,flip=mix(label,front,other,amount) if amount else (programs()[label][front],[],False)
    return dict(name=label,first=front,other=other,amount=round(amount,6),pieces=parts,pairs=pairs,
                reflected=flip,rectangles=variant=='blocks')

def decode(op):
    label=op['name'];bank=dictionary(families()[label])
    alt=programs()[label][op['other']]
    weights={i:(j,w) for i,j,w in op['pairs']}
    pic=np.zeros((N,N,4),'f')
    for i,t in enumerate(op['pieces']):
        x,y,w,h=[int(round(a)) for a in t[:4]]
        if min(w,h)<=0:continue
        x=np.clip(x,0,N-1);y=np.clip(y,0,N-1)
        w=min(w,N-x);h=min(h,N-y)
        if op['rectangles']:alpha=np.ones((h,w,1),'f')
        else:
            m=bank[int(t[7])]
            if i in weights:
                j,s=weights[i]
                n=bank[int(alt[j][7])]
                if op['reflected']:n=n[:,::-1]
                m=m+(n-m)*s
            # Disallow holes from weak cluster support on thin strokes.
            a=cv.resize(m,(w,h),interpolation=cv.INTER_LINEAR)
            alpha=np.clip((a-.26)*2.9,0,1)[:,:,None]
        q=pic[y:y+h,x:x+w]
        q+=alpha*(np.array([*t[4:7],255],'f')-q)
    pic[:,:,:3]*=255/np.maximum(1,pic[:,:,3:])
    return np.clip(pic,0,255).round().astype('uint8')
