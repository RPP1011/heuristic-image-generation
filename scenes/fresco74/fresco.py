"""Decompose a Joint scene into a sparse stack of directional paint operations."""
from alloy import Alloy
from paint import render
import cv2 as cv,numpy as np,hashlib

METHODS=['joint','grade','round','fresco','detail','ink']

def grade(x):
    # Warm lights and cool shadows. Apply a single tone curve to every object.
    lab=cv.cvtColor(x,cv.COLOR_BGR2LAB)
    l,a,b=cv.split(lab)
    v=np.arange(256,dtype='f')
    tone=np.interp(v,[0,45,140,215,255],[15,39,148,227,248])
    hue=128+1.21*(v-128)
    y=cv.cvtColor(cv.merge([cv.LUT(t,np.clip(u,0,255).astype('uint8'))
        for t,u in zip((l,a,b),(tone,hue,hue))]),cv.COLOR_LAB2BGR)
    return cv.merge([cv.LUT(t,np.clip(u,0,255).astype('uint8')) for t,u in zip(cv.split(y),
        (v*.89+17,v*.98+2,v*1.04))])

def compile_strokes(x,seed,mode):
    rng=np.random.default_rng(seed+740007)
    rows=[]
    for step,threshold,limit in [(32,0,1024),(16,0,4096),(8,7,7000),(4,12,10000),(2,14,20000)]:
        if step==2 and mode in ('round','fresco'):break
        # Low pass and tensor footprint shrink together. Compute directions from
        # luma but include chromatic detail in the activation criterion.
        n=1024//step
        im=cv.resize(x,(2*n,2*n),interpolation=cv.INTER_AREA)
        lum=cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype('f')
        dx=cv.Sobel(lum,cv.CV_32F,1,0,scale=.125)
        dy=cv.Sobel(lum,cv.CV_32F,0,1,scale=.125)
        def avg(v):return cv.blur(v,(5,5))
        xx,xy,yy=avg(dx*dx),avg(dx*dy),avg(dy*dy)
        a,b=np.indices((n,n)).reshape(2,-1)
        py,px=(np.array([a,b])+.5+rng.uniform(-.39,.39,(2,n*n)))*step
        i,j=np.floor(py*2/step).astype(int),np.floor(px*2/step).astype(int)
        diff=im[i,j].astype('f')-avg(im)[i,j]
        sal=np.sqrt(xx[i,j]+yy[i,j]+.5*np.mean(diff*diff,1))
        strength=sal*(.9+.2*rng.random(n*n))
        chosen=np.flatnonzero(strength>=threshold)
        order=chosen[np.argsort(strength[chosen],kind='stable')[-limit:]]
        i,j,px,py=i[order],j[order],px[order],py[order]
        # Half-angle of the minor tensor eigenvector modulo 180 degrees.
        delta=(xx-yy)[i,j];cross=2*xy[i,j]
        coh=np.hypot(cross,delta)/(36+(xx+yy)[i,j])
        theta=90+np.rad2deg(.5*np.arctan2(cross,delta))
        theta+=rng.normal(0,6+20*(1-coh))
        rad=(1.40 if step==32 else .97)*step*rng.uniform(.87,1.15,len(order))
        stretch=1.12+.94*coh
        if mode=='round':stretch=np.ones_like(stretch)
        color=im[i,j].astype('f')
        # Simulate small local pigment variation. Same random numbers in each arm.
        color+=rng.normal(0,3.5 if step>=8 else 1.5,(len(order),1))
        if mode=='ink' and step<=4:
            dark=np.clip((sal[order]-15)/50,0,1)*np.clip((140-color.mean(1))/65+.55,0,1)
            color+=(np.array([42,28,26])-color)*(.72*dark[:,None])
        strokes=np.column_stack((4*px,4*py,4*rad*stretch,4*rad/stretch,theta%180,np.clip(color,0,255)))
        rows.append(np.rint(strokes).astype(int).tolist())
    return rows

def finish(raw,p,export=False):
    m=p['method74']
    if m=='joint':return raw
    pic=grade(raw)
    if m=='grade':return pic
    rows=compile_strokes(pic,p['seed'],m)
    p['counts']=[len(x) for x in rows]
    out=render(rows)
    if export:
        p['paint']=dict(text=p['text'],seed=p['seed'],method=m,
            fields='x y major minor in quarter pixels, orientation degrees, B G R',
            pixels=hashlib.sha256(out.tobytes()).hexdigest(),levels=rows,
            credits=p['credits'],changes=p['changes'],license=p['license'])
    return out

class Fresco(Alloy):
    def __init__(self,method='fresco'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('joint')
        self.method74=method
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method74']=self.method74
        return p
    def render(self,p):return finish(super().render(p),p)
