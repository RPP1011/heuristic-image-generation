"""Non-neural registration and signed distance transforms shared by fit and generation."""
import cv2 as cv,numpy as np
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
def rgbbyte(arr):return np.clip(np.rint(arr),0,255).astype(np.uint8)
def resize(x,n):
    return cv.resize(x,(n,n),interpolation=cv.INTER_AREA if len(x)>n else cv.INTER_CUBIC)
def gray(x):return cv.cvtColor(x,cv.COLOR_BGR2GRAY)
def blur(x,s):return cv.GaussianBlur(x,(0,0),s)
def distance(mask):
    m=(mask>0).astype('uint8')
    return cv.distanceTransform(m,cv.DIST_L2,5)-cv.distanceTransform(1-m,cv.DIST_L2,5)
def register(target,actual):
    a=rgbbyte(128+target*12)
    b=rgbbyte(128+actual*12)
    flow=cv.calcOpticalFlowFarneback(a,b,None,.5,3,25,4,7,1.5,0)
    v,u=np.indices(target.shape,dtype='f')
    return np.stack((u,v),axis=2)+np.clip(blur(flow,1.8),-13,13)
def warp(img,coords):
    return cv.remap(img,coords,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
def outline(field,area):
    # A fixed area quantile prevents a collection of thin objects vanishing in the average.
    y=field-np.quantile(field,1.-np.clip(area,.04,.925))
    return y.astype('f')
def encode(x):return cv.imencode('.png',rgbbyte(x),[cv.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
