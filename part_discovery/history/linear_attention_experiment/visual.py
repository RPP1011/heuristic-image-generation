"""Single-scale CPU adaptation of the ImageNet patch encoder. No images stored here."""
import numpy as np
from pathlib import Path
D={k:v.astype('f') for k,v in np.load(Path(__file__).with_name('encoder.npz')).items()}
def hist(x):
    # x is a batch of 36x36 RGB images in [0,1].
    gray=x.mean(-1)
    dx=np.zeros_like(gray); dy=np.zeros_like(gray)
    dx[:,:,1:-1]=gray[:,:,2:]-gray[:,:,:-2]
    dy[:,1:-1]=gray[:,2:]-gray[:,:-2]
    ang=np.arctan2(dy,dx)*(4/np.pi)+8
    mag=np.hypot(dx,dy)
    j=ang.astype(np.int32)
    out=np.zeros(x.shape[:-1]+(8,),dtype='f')
    residual=(ang-j)*mag
    np.put_along_axis(out,(j%8)[...,None],(mag-residual)[...,None],axis=-1)
    np.put_along_axis(out,((j+1)%8)[...,None],residual[...,None],axis=-1)
    return np.concatenate([out,x],axis=-1)*255

def matrix(m,n,spacing,radius):
    v=np.arange(n,dtype='f')-(n-1)*.5
    u=(np.arange(m,dtype='f')-(m-1)*.5)*spacing
    w=np.maximum(0,radius-np.abs(u[:,None]-v))
    return w/w.sum(1,keepdims=True)

def blur(x,w):
    return np.einsum('ji,biwd->bjwd',w,np.einsum('ji,bhid->bhjd',w,x,optimize=True),optimize=True)
def patch(x,q):
    return x[:,q[:,None,:,None],q[None,:,None,:]].reshape(len(x),144,4,4,-1)

def project(a,w,b):
    v=a.reshape(len(a),144,128)
    return np.sqrt(v/(v.sum(-1,keepdims=True)+32))@w+b

def encode(x):
    # Pad features at edges and average the two nearest cell alignments
    # to center one query per 3x3 output block.
    assert x.shape[1:]==(36,36,3)
    c=blur(hist(x),matrix(12,36,3,3))
    centers=np.arange(12)[:,None]
    def read(a,stride):
        q=centers+np.arange(4)*stride-(3*stride+1)//2
        ext=np.pad(a,((0,0),(1,1),(1,1),(0,0)),mode='edge')
        sm=(ext[:,:-1,:-1]+ext[:,1:,:-1]+ext[:,:-1,1:]+ext[:,1:,1:])*.25
        return patch(sm,(q+1).clip(0,12))
    near=read(c,1)
    far=read(blur(c[...,:8],matrix(12,12,1,2.25)),3)
    h=project(near[...,:8],D['w'],D['b'])
    f=project(far,D['v'],D['r'])
    rgb=near[...,8:].reshape(len(x),144,2,2,2,2,3).mean((3,5)).reshape(len(x),144,4,3)
    r,g,b=rgb.transpose(3,0,1,2)
    z=np.stack([(r+g+b)/3,(r-g)*2,(r+g-2*b)*.75],-1)
    a,b,c,d=z.transpose(2,0,1,3);m=z.mean(2)
    y,u=np.mgrid[:12,:12].reshape(2,-1).astype('f')/12-5.5/12
    pos=np.stack([8*abs(u)-1,4*y,np.full_like(y,-2)],1)
    col=np.concatenate([m/50,(a+b-c-d)/48,(a+c-b-d)/48,(a+d-b-c)/48,
                        (m-m.mean(1,keepdims=True))/50,np.broadcast_to(pos,m.shape)],-1)
    feat=np.concatenate([h,(col-D['off'])/D['sig'],f],-1).clip(-4,4)
    v=feat[:,:,:71]
    score=(np.concatenate([v,v*v],-1)@D['coef']+D['bias'])/1.6
    score-=score.max(-1,keepdims=True)
    np.exp(score,out=score)
    score/=score.sum(-1,keepdims=True)
    return feat,score

def attend(phi,v):
    # Linear attention, one independent memory per image.
    mem=phi.swapaxes(1,2)@v
    z=phi.sum(axis=1,keepdims=True).swapaxes(1,2)
    return (phi@mem)/np.maximum(phi@z,1e-8)
