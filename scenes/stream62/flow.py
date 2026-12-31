"""Smooth inverse displacement from two silhouettes. No appearance matching or hard cuts."""
from mathops import cv,np,resize,blur,distance,warp

def grid(n):
    y,x=np.indices((n,n),dtype='f')
    return np.stack((x,y),axis=2)
SMALL=grid(96)
FULL=grid(192)

def slope(u):
    # Bound every local bilinear derivative using the largest edge difference.
    dx=np.max(np.linalg.norm(np.diff(u,axis=1),axis=-1))
    dy=np.max(np.linalg.norm(np.diff(u,axis=0),axis=-1))
    return float(np.hypot(dx,dy))

def solve(target,donor):
    # Inverse map. Bring the donor signed distances into the target grid.
    a=resize(distance(target),96)*.5
    b=resize(distance(donor),96)*.5
    d=np.zeros_like(SMALL)
    for scale,sigma in [(18,6.),(15,5.),(12,4.),(10,3.),(8,2.5),(6,2.),(5,1.6)]:
        v=warp(b,SMALL+d)
        err=np.clip(a-v,-scale,scale)
        grad=np.stack([cv.Sobel(q,cv.CV_32F,i,j,ksize=3)*.0625
                       for q in [a+v] for i,j in [(1,0),(0,1)]],axis=2)
        weight=np.exp(-np.minimum(np.abs(a),np.abs(v))/scale)
        step=grad*(weight*err/(.45+(grad*grad).sum(2)+(err/5)**2))[:,:,None]
        d+=blur(step,sigma)
    # A global bound keeps the field continuous and strictly short of a fold,
    # including across all previous part boundaries. Interpolate displacements.
    d=resize(d,192)*2
    d*=min(1.,.82/max(1.e-6,slope(d)),30./max(.01,float(np.linalg.norm(d,axis=2).max())))
    return d

def extend(x,inside):
    _,labels=cv.distanceTransformWithLabels((~inside).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    return x[inside][labels-1]

def deform(target,donor,pigment,strength,fixed=False):
    offset=solve(target,donor)*strength
    coords=FULL+offset
    ink=warp(extend(pigment,donor),coords)
    # Treat out-of-canvas samples as exterior, not as stretched boundary pixels.
    moving=cv.remap(distance(donor),coords,None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=-4.)
    inside=target if fixed else moving>0
    return ink,inside,offset
