"""A non-neural texture program with shared, contrast-normalized marks at two scales."""
import base64,zipfile
from functools import lru_cache
import cv2 as cv,numpy as np
from vista import Vista
from flow import extend
from relief import paths
METHODS=['vista','wash','shuffle','sample','marks','photo']

def b64(a):return base64.b64encode(a).decode()
def unpack(s):return np.frombuffer(base64.b64decode(s),np.uint8)
def zoom(x,n):return cv.resize(x,(n,n),interpolation=cv.INTER_CUBIC)
def tiles(x):
    k=len(x)//8
    return x.reshape(k,8,k,8).transpose(0,2,1,3).reshape(k*k,64)
def unroll(x,k):
    return x.reshape(k,k,8,8).transpose(0,2,1,3).reshape(k*8,k*8)
def book(data):return np.frombuffer(data,np.int8).reshape(-1,64).astype('f')/32
def apply(dictionary,tokens,k,rng=None):
    ids=tokens[:,0]
    if rng is not None:
        ids=ids.copy()
        active=tokens[:,1]>0
        ids[active]=rng.permutation(ids[active])
    return unroll(dictionary[ids]*tokens[:,1,None],k)

@lru_cache(2)
def archive(extra):return zipfile.ZipFile('regions.zip' if extra else 'atlas.zip')
def photograph(key):
    return archive(int(key)>=100000000).read(str(key)+'.webp')
def photo(data):return cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR).astype('f')

def decode(lib,p):
    spec=p['marks']
    if 'photo' in spec:return photo(base64.b64decode(spec['photo']))
    grid=unpack(spec['wash']).reshape(12,12,3).astype('f')
    pigment=zoom(grid,192)
    if 'levels' not in spec:return pigment
    rng=np.random.default_rng(p['grain_seed']+7053) if spec['shuffle'] else None
    for k,s in zip((12,24),spec['levels']):
        tokens=unpack(s['codes']).reshape(k*k,2)
        stroke=apply(lib.markbook,tokens,k,rng)
        pigment+=s['gain']*zoom(stroke,192)[:,:,None]
    return pigment

class Marks(Vista):
    def __init__(self,method='marks'):
        if method not in METHODS:raise ValueError(method)
        super().__init__()
        self.mode70=method
        if method in ('wash','shuffle','sample','marks'):
            self.fitted=zipfile.ZipFile('patterns.zip')
            self.lib.markbook=book(self.fitted.read('book.bin'))
            if method=='sample':
                self.transitions=np.frombuffer(self.fitted.read('child.bin'),np.uint8).reshape(257,4,128,2)
    def plan(self,text,seed):
        p=super().plan(text,seed)
        m=p['method70']=self.mode70
        if m=='vista':return p
        for q in p['layers']:
            if 'figure' in q:continue
            key=q['donors'][1]
            if m=='photo':
                q['marks']=dict(photo=b64(photograph(key)))
                continue
            v=self.fitted.read(str(key)+'.bin')
            assert len(v)==1872
            spec=q['marks']=dict(wash=b64(v[:432]))
            if m=='wash':continue
            coarse=v[432:720]
            if m=='sample':
                parent=np.frombuffer(coarse,np.uint8).reshape(144,2).astype('i')
                ids=np.where(parent[:,1]>0,parent[:,0],256)
                rng=np.random.default_rng(q['grain_seed']+70723)
                detail=self.transitions[ids[:,None],np.arange(4),rng.integers(128,size=(144,4))].copy()
                gain=(parent[:,1,None]+6)/32
                detail[:,:,1]=np.clip(np.rint(detail[:,:,1]*gain),0,255)
                fine=detail.reshape(12,12,2,2,2).transpose(0,2,1,3,4).tobytes()
            else:fine=v[720:]
            spec.update(shuffle=(m=='shuffle'),levels=[dict(gain=1.,codes=b64(a)) for a in (coarse,fine)])
        return p
