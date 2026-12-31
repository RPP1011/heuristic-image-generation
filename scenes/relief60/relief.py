"""Editable outlines, tonal layers, relief lighting and synthesized grain."""
from graft import Engine as Language,supplied,reserved
from compose import prepare
from motif import render,color,COLORS
from mathops import *
from functools import lru_cache
import json,zipfile

METHODS=('clay','print','relief')
N=192
Y,X=np.indices((N,N),dtype='f')
GRID=np.stack([X,Y],axis=2)

class Library:
    def __init__(self):
        self.z=zipfile.ZipFile('vectors.zip')
        self.db=self.get('groups')
        self.planner=self.get('planner')
    @lru_cache(128)
    def get(self,k):return json.loads(self.z.read(str(k)+'.json'))

def paths(polys):
    a=np.zeros((N,N),'uint8')
    if polys:cv.fillPoly(a,[np.array(p,'i').reshape(-1,2) for p in polys],1)
    return a

def relief(field):
    # A smooth cap over each connected region, lit from the upper left.
    h=blur(np.sqrt(np.clip(field,0,35)+1),2.4)
    gx=cv.Sobel(h,cv.CV_32F,1,0)*.33
    gy=cv.Sobel(h,cv.CV_32F,0,1)*.33
    n=(.53*gx+.64*gy+.55)/np.sqrt(gx*gx+gy*gy+1)
    return 55*(n-.55)+16*np.maximum(n,0)**9

def noise(rng):
    q=rng.standard_normal((N,N),dtype=np.float32)
    return q-blur(q,1.1)

def surface(lib,p,method):
    a,b=p['donors']
    first,second=lib.get(a),lib.get(b)
    field=distance(paths(first['outline']))
    other=distance(paths(second['outline']))
    if p['reflect']:other=other[:,::-1].copy()
    ratio=p['source_ratios']
    amount=p['warp'] if method=='relief' else 0.
    coords=GRID
    if amount:
        # Pull both silhouette and markings through the same bounded displacement.
        aim=field+amount*np.clip(other-field,-21.,21.)
        small=register(resize(aim,96)*.5,resize(field,96)*.5)
        flow=resize(small-GRID[:96,:96],N)*2.
        coords=GRID+np.clip(flow,-9,9)
        field=warp(field,coords)
        field+=.25*amount*np.clip(other-field,-4.,4.)
    p['ratio']=float(np.exp((1-amount)*np.log(ratio[0])+amount*np.log(ratio[1])))
    matte=np.clip(.5+.7*field,0,1).astype('f')
    if matte.max()<.8:raise ValueError('empty layer')
    if method=='clay':
        pigment=np.broadcast_to(np.array(first['clay'],'f'),(N,N,3)).copy()
    else:
        # Alternating polygon fill preserves holes. Ordered levels tolerate crossings.
        stack=np.stack([paths(polys) for polys in first['marks']])
        labels=stack.sum(axis=0)
        palette=np.array(first['palette'],'f')
        pigment=blur(palette[labels],.84)
        if amount:pigment=warp(pigment,coords)
    # Material amplitude comes from both partners. Phases are generated from scratch.
    rng=np.random.default_rng(p['grain_seed'])
    fine,mid=np.sqrt((np.square(first['rms'])+np.square(second['rms']))*.5)
    grit=noise(rng)*min(12,fine*.72)
    soft=resize(rng.standard_normal((36,36),dtype=np.float32),N)
    fluct=grit+soft*min(5.,mid*.18)
    raw=pigment+(p['light']*relief(field)+p['grain']*fluct)[:,:,None]
    return np.clip(raw,0,255).astype('f'),matte

def paint(lib,p,method):
    raw,mask=surface(lib,p,method)
    if p.get('tone'):
        hue=color(COLORS[p['tone']])
        light=gray(raw)
        val=(light-np.mean(light[mask>.5]))[:,:,None]
        raw=.25*raw+.75*np.clip(hue+val*.95,0,255)
    size=1024*p['extent']
    r=np.clip(p['ratio'],.09,11.)
    w=max(10,int(size*min(1,r)));h=max(10,int(size*min(1,1/r)))
    if p['mirror']:raw=raw[:,::-1];mask=mask[:,::-1]
    margin=int(.13*size)+4
    data=cv.copyMakeBorder(cv.resize(rgbbyte(raw),(w,h),interpolation=cv.INTER_CUBIC),margin,margin,margin,margin,cv.BORDER_REPLICATE)
    matte=cv.copyMakeBorder(cv.resize(mask,(w,h)),margin,margin,margin,margin,cv.BORDER_CONSTANT)
    H,W=matte.shape
    matrix=cv.getRotationMatrix2D((W/2,H/2),p['turn'],1)
    return cv.warpAffine(data,matrix,(W,H)),cv.warpAffine(matte,matrix,(W,H))

class Engine:
    # Only borrow the transparent phrase rewrite. No texture atlas or pose bank.
    rewrite=Language.rewrite
    def __init__(self,method='relief'):
        if method not in METHODS:raise ValueError(method)
        self.method=method
        self.old=reserved()
        self.terms=self.known=supplied()
        self.lib=Library()
    def plan(self,text,seed):
        query,trace=self.rewrite(text)
        plan=prepare(self.lib.planner,self.lib,query,seed)
        plan.update(text=text,links=trace,policy=self.method)
        for j,p in enumerate(plan['layers']):
            samples=self.lib.db[p['kind']][p['view']]['samples']
            p['source_ratios']=[samples[str(k)]['ratio'] for k in p['donors']]
            p.update(grain_seed=seed+9731+103*j,grain=1.,light=1.,warp=round(.76*(1-p['share']),6))
        return plan
    def render(self,p):
        return render(None,p,p['policy'],paint_object=lambda db,q,ink,style:paint(self.lib,q,style))
