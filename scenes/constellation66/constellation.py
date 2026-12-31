"""Render a relational layout while keeping foreground identities and the field fixed."""
import numpy as np,cv2 as cv
from gesture import figure,prop_layer
from layout import layouts,normalize
from vista import Vista
METHODS=['vista','classes','context','guard']

def move(q,pose):
    x,y,d=map(float,pose)
    if 'figure' in q:
        r=q['figure']
        s=d/q['extent']
        points=(np.array(r['xy'])-1024*np.array([q['x'],q['y']]))*s+[1024*x,1024*y]
        r.update(scale=round(r['scale']*s,6),xy=points.round(6).tolist())
    q.update(x=x,y=y,extent=d)

def geometry(p):
    return np.array([[q['x'],q['y'],q['extent']] for q in p['layers']])

def stamp(lib,q):
    if 'figure' in q:
        img=np.zeros((160,160,3),np.uint8)
        r=q['figure'];s=112/(1024*q['extent'])
        pos=(np.array(r['xy'])-1024*np.array([q['x'],q['y']]))*s+80
        figure(img,dict(r,xy=pos,scale=s*r['scale']))
        return (img.max(2)>5).astype('uint8')
    _,m,_,_=prop_layer(lib,dict(q,x=.5,y=.5,extent=.4))
    a=np.zeros((160,160),'uint8')
    dim=tuple(max(1,round(v*112/409.6)) for v in m.shape[::-1])
    w,h=dim;x=80-w//2;y=80-h//2
    a[y:y+h,x:x+w]=cv.resize(m,dim)>.5
    return a

def occlusion(mattes,actor,pose):
    # Reproduce the inherited painter's actual back-to-front order.
    order=list(range(len(pose)))
    if any(actor):order.sort(key=lambda i:1 if actor[i] else 0 if pose[i,2]>=.32 else 2)
    seen=np.zeros((192,192),'uint8');lost=[0.]*len(pose)
    for i in reversed(order):
        x,y,d=pose[i]
        s=192*d/112
        m=cv.warpAffine(mattes[i],np.array([[s,0,x*192-s*80],[0,s,y*192-s*80]]),
                        (192,192),flags=cv.INTER_NEAREST)
        lost[i]=round(1-cv.countNonZero(m & (1-seen))/max(1,cv.countNonZero(m)),5)
        seen|=m
    return lost

def guard(lib,p,b,old):
    # Optimize relative separation and a nonlinear size floor on projected silhouettes.
    mattes=[stamp(lib,q) for q in p['layers']]
    actor=['figure' in q for q in p['layers']]
    options=[]
    for floor in (0.,.44,.76):
        for spread in (1.,1.2,1.5,1.95,2.6):
            t=b.copy()
            t[:,2]+=floor*np.maximum(0,old[:,2]-t[:,2])
            t[:,:2]=(t[:,:2]-.5)*spread+.5
            t=normalize(t)
            candidates=[t]
            if spread==1. and not floor:candidates.insert(0,b)
            for v in candidates:
                hidden=occlusion(mattes,actor,v)
                cost=(4*np.square(np.maximum(0,np.array(hidden)-.15)).sum()
                     +.21*np.square(np.maximum(0,np.log(old[:,2]/v[:,2]))).sum()
                     +.40*np.square(v-b).sum())
                options.append((float(cost),v,hidden))
    best=min(options,key=lambda z:z[0])
    return best[1],dict(before=options[0][2],after=best[2],cost=round(best[0],6))

class Constellation(Vista):
    def __init__(self,method='guard'):
        if method not in METHODS:raise ValueError(method)
        super().__init__()
        self.mode66=method
        if method!='vista':layouts()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method66']=self.mode66
        if self.mode66=='vista':return p
        decision=layouts().solve(p,self.mode66!='classes')
        if decision:
            old=geometry(p)
            p.pop('operator',None)
            b=np.array(decision['proposed'])
            if self.mode66=='guard':b,decision['visibility']=guard(self.lib,p,b,old)
            decision['old']=old.tolist()
            decision['final']=b.round(7).tolist()
            for q,t in zip(p['layers'],decision['final']):move(q,t)
            p['layout']=decision
        return p
