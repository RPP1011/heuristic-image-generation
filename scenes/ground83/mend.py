"""Recover an object's own texture in areas occupied by other labeled instances."""
import cv2 as cv,numpy as np,base64
def restore(img,mask,op,seed):
    if not op:return img,mask
    hole=cv.imdecode(np.frombuffer(base64.b64decode(op['mask']),np.uint8),0)
    hole=cv.dilate(hole,np.ones((7,7),np.uint8))>0
    valid=mask & ~hole
    if valid.sum()<max(220,.13*mask.sum()):return img,mask
    # Continue only the outer contour through covered regions of a likely support.
    if op['complete']:
        hull=np.zeros_like(hole,np.uint8)
        cv.fillConvexPoly(hull,cv.convexHull(cv.findNonZero(mask.astype('uint8'))),1)
        mask=mask|(hole & (hull>0))
    fill=mask&hole
    if not np.any(fill):return img,mask
    # Normalized convolution at increasing length scales. Bound contrast on large holes.
    known=valid.astype('f')
    tint=np.median(img[valid],axis=0)
    out=np.broadcast_to(tint,img.shape).copy()
    for s in (24,10,4):
        # Work at quarter scale for wide kernels.
        def smooth(a):
            return cv.resize(cv.GaussianBlur(cv.resize(a,(48,48),interpolation=cv.INTER_AREA),(0,0),s/4),(192,192))
        weight=smooth(known)[:,:,None]
        approx=smooth(known[:,:,None]*img)/np.maximum(weight,.0001)
        out+=np.clip(weight*4,0,1)*(approx-out)
    rng=np.random.default_rng(442001+int(seed))
    delta=img-cv.GaussianBlur(img,(0,0),1.3)
    samples=delta[cv.erode(known,np.ones((3,3),np.uint8))>0]
    if len(samples):
        out[fill]+=np.clip(samples[rng.integers(len(samples),size=int(fill.sum()))],-15,15)
    return np.where(fill[:,:,None],out,img).astype('f'),mask
