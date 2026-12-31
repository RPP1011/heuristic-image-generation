"""Inspect the local shape and lighting cues for a material. No training dependencies."""
import cv2 as cv,numpy as np
from functools import lru_cache
from pathlib import Path
cv.setNumThreads(1)
N=144
NAMES=['x','y','blue','green','red','chroma','depth','normal x','normal y','patch depth',
       'patch normal x','patch normal y','local light','nearby light','edge contrast','coverage','relative height']
def features(im):
    y,x=np.indices(im.shape[:2],dtype='f')
    b,g,r,a=cv.split(im.astype('f'))
    mask=(a>=128).astype('uint8')
    l=(b*.114+g*.587+r*.299)
    blur=lambda t,s:cv.GaussianBlur(t,(0,0),s)
    def relief(m):
        d=cv.distanceTransform(m,cv.DIST_L2,5)
        h=blur(np.sqrt(d),2.4)
        return d,cv.Sobel(h,cv.CV_32F,1,0),cv.Sobel(h,cv.CV_32F,0,1)
    d,u,v=relief(mask)
    edge=np.max(cv.morphologyEx(im[:,:,:3],cv.MORPH_GRADIENT,np.ones((3,3),'uint8')),2)
    f,h,k=relief(mask*(edge<32))
    near=blur(mask.astype('f'),7)
    light=lambda s:l-blur(l*mask,s)/np.maximum(.001,blur(mask.astype('f'),s))
    return np.stack([x,y,b,g,r,np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b]),
        d,u,v,f,h,k,light(3),light(11),edge,near,d/max(.01,float(d.max()))],2).astype('f')

def predict(X,trees):
    # A node stores left, right, feature index, threshold and three BGR offsets.
    ix=np.arange(len(X))
    y=np.zeros((len(X),3),'f')
    for t in trees:
        j=np.zeros(len(X),np.int32)
        while True:
            f=t[j,2].astype(np.int32)
            active=f>=0
            if not active.any():break
            q=ix[active];k=j[q]
            side=(X[q,f[q]]>t[k,3]).astype(int)
            j[q]=t[k,side].astype(np.int32)
        y+=t[j,4:7]
    return y/len(trees)

def path(x,t):
    j=0
    while t[j,2]>=0:
        a,b,f,h=t[j,:4];f=int(f)
        print(NAMES[f],round(float(x[f]),3),'<=' if x[f]<=h else '>',round(float(h),3))
        j=int(a if x[f]<=h else b)
    print('BGR shift',t[j,4:].round(2))
