"""Exact CPU encoder up to the 71-dimensional input to Gaussian scoring."""
from encode_cpu import *
def prequant(img,s):
    rgb=scale(img,s)
    gray=rgb.sum(2)
    dx=np.zeros_like(gray);dy=np.zeros_like(gray)
    dx[:,1:-1]=(gray[:,2:]-gray[:,:-2])/3
    dy[1:-1]=(gray[2:]-gray[:-2])/3
    phase=np.arctan2(dy,dx)*(4/np.pi)+8
    mag=(dx*dx+dy*dy)**.5
    j=phase.astype('i');f=(phase-j)*mag
    hist=np.zeros((s*s,11),'f');ii=np.arange(s*s)
    hist[ii,j.ravel()%8]=(mag-f).ravel()
    hist[ii,(j.ravel()+1)%8]=f.ravel()
    hist[:,8:]=rgb.reshape(-1,3)
    a=scale(half(hist).reshape(s,s,11),s//3)
    q=np.lib.stride_tricks.sliding_window_view(a,(4,4),axis=(0,1)).transpose(0,1,3,4,2).reshape(-1,4,4,11)
    h=q[...,:8].reshape(-1,128)
    h=half(np.sqrt(half(h/(half(half(h.sum(1,keepdims=True))+32)))))
    h=half(h@D['w'])+D['b']
    rgb=half(q[...,8:].reshape(-1,2,2,2,2,3).mean((2,4)))
    r,g,b=rgb.reshape(-1,4,3).transpose(2,0,1)
    a,b,c,d=np.stack([(r+g+b)/3,(r-g)*2,(r+g-2*b)*.75],2).transpose(1,0,2)
    col=np.hstack([(a+b+c+d)/200,(a+b-c-d)/48,(a+c-b-d)/48])
    z=np.hstack([h,(col-D['off'][:9])/D['sig'][:9]]).clip(-4,4)
    return z.reshape(s//3-3,s//3-3,71)
