"""Learned relative arrangements with a projected visibility and framing objective."""
import cv2 as cv,numpy as np
from gesture import figure,prop_layer
from plan import read
from functools import lru_cache
from itertools import combinations
@lru_cache(1)
def database():return read('modes')['rows']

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


def edges(p,old):
    out=[]
    for i,j in combinations(range(len(old)),2):
        a,b=p['layers'][i]['kind'],p['layers'][j]['kind']
        key='|'.join(sorted([a,b]))
        if key not in database():continue
        modes=database()[key]
        u,v=old[i],old[j]
        sign=1 if v[0]>=u[0] else -1
        observed=np.array([abs(v[0]-u[0])/max(u[2],v[2]),(v[1]-u[1])/max(u[2],v[2]),np.log(v[2]/u[2])])
        def orient(z):
            return np.array(z)*[1,1 if a<b else -1,1 if a<b else -1]
        def score(r):
            n,x,s=r
            d=(observed-orient(x))/([.45,.38,.65]+np.array(s))
            return float(np.dot(d,d)*.31-np.log(n))
        n,x,s=min(modes,key=score)
        mu=orient(x)
        mu[0]*=sign
        out.append(dict(i=i,j=j,n=n,key=key,mu=mu.tolist(),spread=s))
    return out

def solve(old,edges):
    n=len(old)
    # Fit relative log sizes first, then convert normalized displacements into scene units.
    a=np.eye(n)
    r=np.log(old[:,2]);b=r.copy()
    L=np.zeros((n,n))
    for e in edges:
        i,j=e['i'],e['j']
        row=a[j]-a[i]
        c=1.9*e['n']/(e['n']+24)
        L+=c*np.outer(row,row)
        b+=row*c*e['mu'][2]
    sizes=np.exp(np.linalg.solve(a+L,b))
    sizes=np.maximum(.64*old[:,2],np.minimum(1.7*old[:,2],sizes))
    b=old[:,:2].copy()
    for e in edges:
        i,j=e['i'],e['j']
        c=1.9*e['n']/(e['n']+24)
        d=c*max(sizes[i],sizes[j])*np.array(e['mu'][:2])
        b[j]+=d;b[i]-=d
    centers=np.linalg.solve(a+L,b)
    return np.column_stack([centers,sizes])

def arrange(lib,p):
    old=geometry(p)
    if not len(old):return
    links=edges(p,old)
    layers=p['layers']
    masks=[stamp(lib,q) for q in layers]
    bounds=[]
    for m in masks:
        y,x=np.where(m>0)
        if not len(x):return
        bounds.append([(x.min()-80,y.min()-80),(x.max()-80,y.max()-80)])
    bounds=np.array(bounds)/112.
    def fit(v):
        corners=v[:,:2,None].transpose(0,2,1)+bounds*v[:,2,None,None]
        lo=corners[:,0].min(0);hi=corners[:,1].max(0)
        scale=min(.885/max(max(hi-lo),.03),1.32,.94/v[:,2].max())
        z=v.copy()
        z[:,:2]=(v[:,:2]-(lo+hi)/2)*scale+[.50,.51]
        z[:,2]*=scale
        return z
    actors=['figure' in q for q in layers]
    def evaluate(v):
        order=list(range(len(v)))
        if any(actors):
            order.sort(key=lambda i:1 if actors[i] else 0 if v[i,2]>=.32 else 2)
        elif 'operator' in p:order=p['operator']['order']
        seen=np.zeros((160,160),'uint8')
        area=np.zeros(len(v));loss=np.zeros(len(v))
        for i in reversed(order):
            x,y,d=v[i]
            s=160*d/112
            m=cv.warpAffine(masks[i],np.array([[s,0,160*x-s*80],[0,s,160*y-s*80]]),(160,160),flags=cv.INTER_NEAREST)
            shown=cv.countNonZero(m&(1-seen))
            area[i]=shown/(160*160)
            loss[i]=max(0,1-shown/max(1,cv.countNonZero(masks[i])*s*s))
            seen|=m
        geom=0.
        for e in links:
            x,y,a=v[e['i']];u,w,b=v[e['j']]
            z=np.array([(u-x)/max(a,b),(w-y)/max(a,b),np.log(b/a)])
            delta=(z-e['mu'])/(np.array(e['spread'])+[.35,.30,.65])
            geom+=min(8.,float(delta@delta))
        value=(.56*geom/max(1,len(links))+5*np.mean(np.maximum(0,loss-.14)**2)
              -.43*np.mean(np.log(.003+area))+.20*np.mean(np.log(v[:,2]/old[:,2])**2))
        return float(value),loss.round(4).tolist(),area.round(5).tolist()
    z=solve(old,links)
    choices=[(old,0.,1.)]
    for blend in ([0.,.55,1.] if links else [0.]):
        for spread in ([1.,1.26,1.6] if len(old)>1 else [1.]):
            u=(1-blend)*old+blend*z
            u[:,:2]=.5+spread*(u[:,:2]-.5)
            choices.append((fit(u),blend,spread))
    stats=[evaluate(a) for a,_,_ in choices]
    j=int(np.argmin([x[0] for x in stats]))
    final,blend,spread=choices[j]
    if j:
        for q,v in zip(layers,final.round(7)):move(q,v)
    p['framing']=dict(links=links,old=old.tolist(),candidate=j,blend=blend,spread=spread,
        before=stats[0],after=stats[j])
