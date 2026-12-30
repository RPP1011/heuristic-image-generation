"""Controls for a frozen parent. No source photos, annotations or fitted-estimator updates at draw time."""
from pathlib import Path
from scipy.fft import idctn
import cv2,numpy as np
from round7.context import D,N,feat,predict,core,gap
H,W=112,176
Y,X=np.indices((H,W),dtype='f')
grid=np.stack([X,Y],2)
P=(W-1)/2;Q=(H-1)/2;L=W/1.84
anchors=np.array([[P-L/2,Q],[P+L/2,Q]],'f')
def load():
    f=dict(np.load('round6/models/recur0.npz'))
    s=dict(np.load(D/'local.npz'))
    p=f['selected']
    width=np.median(p[:,[3,6]]/np.linalg.norm(p[:,1:3]-p[:,4:6],axis=1)[:,None]*L)
    g=dict(np.load(D/'interior.npz'))
    s.update(fit=f['fit'],width=width,interior=g['all'],frozen=f['images'],seed=int(f['seed']))
    return s
def draw(s,z):
    v=s['fit'][0]+np.asarray(z,dtype='d')@s['fit'][1:]
    a=idctn(v[:68*104].reshape(68,104),s=(H,W),norm='ortho')
    flow=idctn(v[68*104:].reshape(14,22,2),s=(H,W),axes=(0,1),norm='ortho')/6
    return a.astype('f'),flow.astype('f')
def remap(a,uv):
    return cv2.remap(a,uv.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
def raster(a):return a.round().clip(0,255).astype('uint8')
def decode(a,flow):
    return remap(a,grid-flow)
def square(a,c,w):
    uv=(np.arange(N,dtype='f')-(N-1)/2)*(2*w/N)
    return remap(a,np.stack(np.meshgrid(uv+c[0],uv+c[1]),axis=-1))
def toframe(tile,c,w):
    return remap(tile,(grid-c)*(N/(2*w))+(N-1)/2)
def smooth(r,lo,hi):
    t=np.clip((r-lo)/(hi-lo),0,1)
    return 1-t*t*(3-2*t)
def frame(s,separation,scale):
    # C1 transition to identity. Repeated feature anchors set the scale. No shape-specific mask.
    dest=(anchors-[P,Q])*separation+[P,Q]
    uv=grid.copy()
    for c,d in zip(anchors,dest):
        x,y=d
        a=s['width']*.59*scale
        weight=smooth(abs(X-x),a,.48*L)*smooth(abs(Y-y),a,1.8*s['width'])
        delta=c-d+(grid-d)*(1/scale-1)
        uv+=weight[...,None]*delta
    return dest.astype('f'),uv
def prototypes(s,group):
    if group=='inner':return s['interior']
    p=s['proto']*54
    return feat(p)
def classify(s,x,group='old'):
    p=prototypes(s,group)
    d=p[1]-p[0]
    return ((feat(x)-p.mean(0))@d)/(d@d)
def transfer(s,a,mode,group):
    # Resynthesize a feature from its target mean and retain a fraction of the source texture.
    c=anchors[0];w=s['width']
    x=square(a,c,w)
    start=int(classify(s,x[None],group)[0]>0)
    dest=1-start if mode=='swap' else start if mode=='same' else int(mode)
    pri=prototypes(s,group)[dest]
    center=x[core]
    matched=pri*max(center.std(),24)+center.mean()
    delta=np.zeros((N,N),'f')
    delta[core]=matched-center
    # Smoothly end the replacement at the edge of the proposal.
    weight=smooth(abs(X-c[0])/w,.35,.51)*smooth(abs(Y-c[1])/w,.35,.51)
    return (a+.90*weight*toframe(delta,c,w)).astype('f'),start,dest
def complete(s,x,c,w):
    local=square(x,c,w).astype('f')
    base,ridge,_=predict(s,local[None])
    context=base[0]+s['beta']*(ridge[0]-base[0])
    delta=np.zeros_like(local)
    delta[gap]=context-local[gap]
    r=np.maximum(abs(X-c[0]),abs(Y-c[1]))/w
    return x+toframe(delta,c,w)*(1-smooth(r,.50,.57))*smooth(r,.68,.75)
def refine(s,a,f,uv,center,span,mode,group):
    # Feedback on the decoded view. A single local appearance direction, global coefficients locked.
    # This score is a control objective, never an independent test.
    w=s['width']
    before=decode(a,f)
    start=int(classify(s,square(before,anchors[0],w)[None],group)[0]>0)
    dest=1-start if mode=='swap' else start if mode=='same' else int(mode)
    target=(2*dest-1)*.45
    proto=prototypes(s,group)
    raw=proto[1]-proto[0]
    unit=np.zeros((N,N),'f')
    unit[core]=raw*40
    # Put the requested feature variation into the parent appearance field.
    # Invert the learned flow locally so that the decoder can read the variation in image coordinates.
    xy=grid.copy()
    for _ in range(4):xy=grid+remap(f,xy)
    c=anchors[0]
    taper=smooth(abs(X-c[0])/w,.37,.51)*smooth(abs(Y-c[1])/w,.37,.51)
    direction=remap(toframe(unit,c,w)*taper,xy)
    direction=direction.astype('f')
    def margin(v):
        im=remap(a+v*direction,uv)
        return float(classify(s,square(im,center,span)[None],group)[0])
    step=0.
    for _ in range(5):
        gap=target-margin(step)
        if abs(gap)<.005:break
        slope=(margin(step+.1)-margin(step-.1))/.2
        if slope<=.01:break
        step=float(np.clip(step+gap/slope,-3,3))
    return a+step*direction,start,dest
def edit(s,z,separation=1.,scale=1.,mode=None,group='old',repair=True,feedback=False):
    a,f=draw(s,z);start=dest=None
    centers,uv=frame(s,separation,scale)
    # Compose the new coordinates with the original learned flow before a single decode.
    coords=uv-remap(f,uv)
    if mode is not None:
        if feedback:a,start,dest=refine(s,a,f,coords,centers[0],scale*s['width'],mode,group)
        else:a,start,dest=transfer(s,a,mode,group)
    x=remap(a,coords)
    if repair:
        for j,c in enumerate(centers):
            if separation!=1. or scale!=1. or (mode is not None and j==0):
                x=complete(s,x,c,s['width']*scale)
    return raster(x),start,dest
cases={'feedback':dict(mode='swap',feedback=True),'inner_feedback':dict(mode='swap',group='inner',feedback=True),
       'combined':dict(mode='swap',feedback=True,separation=1.20,scale=1.15),
       'spacing':dict(separation=1.2),'size':dict(scale=1.15),'swap':dict(mode='swap'),
       'same':dict(mode='same'),'joint':dict(separation=1.2,scale=1.15,mode='swap'),
       'interior':dict(mode='swap',group='inner'),'interior_same':dict(mode='same',group='inner')}
def draws(s):return .55*np.random.default_rng(s['seed']).normal(size=(16,6))
def main():
    (D/'work').mkdir(parents=True,exist_ok=True)
    s=load();z=draws(s)
    out={'z':z,'original':np.stack([edit(s,q)[0] for q in z])}
    np.testing.assert_array_equal(out['original'],s['frozen'])
    for key,kw in cases.items():
        for repair in (False,True):
            r=[edit(s,q,**kw,repair=repair) for q in z]
            out[key+('' if repair else '_raw')]=np.stack([x[0] for x in r])
        if 'mode' in kw:out[key+'_types']=np.array([x[1:] for x in r])
    np.savez_compressed(D/'draws.npz',**out)
    for ks in [['original','spacing','size','swap','same','joint'],['original','swap','same','interior','interior_same']]:
        panel=np.vstack([np.hstack(out[k][:4]) for k in ks])
        cv2.imwrite(str(D/('work/preview'+str(len(ks))+'.png')),panel)
    print('All original draws exactly reproduced.')
if __name__=='__main__':main()
