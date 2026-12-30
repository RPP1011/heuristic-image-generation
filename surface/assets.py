"""Fit local shape edits from training-only correspondences for the offline demo."""
import numpy as np
import json,base64
from pathlib import Path
from paint import neighbors,profile,composite
from contour import G
from scipy.ndimage import gaussian_filter
from PIL import Image

def motion(m,refs):
    u,top,h=profile(m)
    center=top+.5*h
    x=np.arange(64)
    def displacement(q):
        u2,t2,h2=profile(q)
        x2=np.interp(u,u2,x)
        dy=np.interp(x2,x,t2+h2*.5)-center
        height=.5*(np.interp(x2,x,h2)-h)
        return gaussian_filter(np.array([x2-x,dy,height]),(0,2.2))
    obs=np.stack([displacement(q) for q in refs])
    obs-=obs.mean(0)
    obs[:,:,~m.any(0)]=0
    _,singular,axes=np.linalg.svd(obs.reshape(len(obs),-1),full_matrices=False)
    modes=(axes[:2]*singular[:2,None]/np.sqrt(len(obs)-1)).reshape(2,3,64)
    # Stable sign for the two editable directions.
    for a in modes:
        if a.flat[np.argmax(abs(a))]<0:a*=-1
    return np.vstack([center,h,*modes]).round(4).tolist()

def build():
    d=np.load(G/'masks.npz')
    train=np.unpackbits(d['bits'][d['split']<8],axis=2).astype(bool)
    masks=np.unpackbits(np.load('shapes.npz')['bits'][:48],axis=2).astype(bool)
    bank=neighbors(train,masks,48)
    textures=np.load('textures.npz')['values']
    examples=[]
    start=0
    sheet=np.asarray(Image.open('generated.png'))[::2,::2]
    for i,(m,ix) in enumerate(zip(masks,bank)):
        n=m.sum()
        tex=textures[:,start:start+n]
        img=np.zeros((64,64,3),'f')
        img[m]=tex[0]/255
        im=composite(img,m)
        if i<32:
            expected=sheet[i//8*64:i//8*64+64,i%8*64:i%8*64+64]
            assert np.max(np.abs(im.astype(int)-expected))<=1
        examples.append(dict(shape=motion(m,train[ix]),
            pixels=np.flatnonzero(m.ravel()).tolist(),
            alpha=np.rint(gaussian_filter(m.astype('f'),.58)[m]*255).astype(int).tolist(),
            paint=base64.b64encode(tex.tobytes()).decode()))
        start+=n
    assert start==textures.shape[1]
    db=dict(examples=examples,color=json.loads(Path('color.json').read_text())['weights'])
    Path('studio.json').write_text(json.dumps(db,separators=(',',':')))
    print('verified all 32 studio reconstructions against the rendered sheet')
if __name__=='__main__':build()
