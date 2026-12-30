"""Invert frozen visual features from an arbitrary full frame. No training data needed."""
import sys
from compact import choices,input_at
from continuous import model_input, select, prequant
from reconstruct import *
from encode_cpu import composite,words
def encode(img):
    z=prequant(img,168);a=words(img,168)
    b,_=composite(a)
    p=np.lib.stride_tricks.sliding_window_view(b,(9,9))[...,::4,::4]
    r=(V['w1'][p].reshape(-1,288)/3).astype('e').astype('f')
    c=(r@C).astype('e').astype('f').argmax(1).astype('int16').reshape(41,41)
    return {'L0':a,'L1':b,'L2':c},z
def predict(grids,z):
    for name in ['L0','L1','L2','L0+L1']:
        with np.load(root/(name+'.npz')) as d:
            yield name,decode(grids,name.split('+'),(d['weight'],d['mu']))
    patch=select(z,np.arange(3136))
    for file,keys,fn in [('continuous',['color','edges','full'],model_input),('compact',choices,input_at)]:
        with np.load(root/(file+'.npz')) as d:
            for k in keys:
                a=fn(patch,k)
                yield k,np.clip(frame(a@d[k+'0']+d[k+'1']),0,255).round().astype('uint8')
def reconstruct(path):
    img=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:raise ValueError(path)
    img=cv2.resize(img,(192,192),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f')
    return dict(predict(*encode(img)))
if __name__=='__main__':
    out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
    for k,a in reconstruct(sys.argv[1]).items():
        assert cv2.imwrite(str(out/(k+'.png')),a[:,:,::-1])
