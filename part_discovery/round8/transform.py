"""An orthonormal recursive change of coordinates, shared across locations. No neural training."""
from pathlib import Path
import numpy as np,cv2,json
from scipy.fft import dctn,idctn
D=Path('round8');W=D/'work';H=128;M=H*H*3;BUDGETS=(6,64,256,1024,4096,16384)
LEVELS=(4,8,16,32,64,128)
cv2.setNumThreads(1)
def images(rows):
    for r in rows:
        a=cv2.imread(str(W/'jpg'/r['file_name']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        yield cv2.resize(a,(H,H),interpolation=cv2.INTER_AREA)[:,:,::-1]
def group(x):
    n,h,_,c=x.shape
    return x.reshape(n,h//2,2,h//2,2,c).transpose(0,1,3,2,4,5).reshape(n,h//2,h//2,4*c)
def ungroup(x):
    n,h,_,c=x.shape
    return x.reshape(n,h,h,2,2,c//4).transpose(0,1,3,2,4,5).reshape(n,h*2,h*2,c//4)
def pca(x):
    a=x.reshape(-1,x.shape[-1]);m=a.mean(0,dtype='d').astype('f')
    cov=np.zeros((len(m),len(m)),float)
    for i in range(0,len(a),8192):
        b=a[i:i+8192].astype('d')-m;cov+=b.T@b
    _,v=np.linalg.eigh(cov);v=v[:,::-1]
    v*=np.sign(v[np.abs(v).argmax(0),np.arange(len(m))])
    return m,v.astype('f')
def forward(x,s,train=False,pairs=None):
    a=group(x.astype('f',copy=False));side=[]
    for l in LEVELS:
        y=group(a)
        if train:s['m%d'%l],s['p%d'%l]=pca(y)
        z=(y-s['m%d'%l])@s['p%d'%l]
        a=z[...,:16].copy()
        detail=z[...,16:].copy()
        if pairs is not None:pairs[l]=(a,detail)
        side.append(detail.reshape(len(y),-1))
    return np.column_stack([a.reshape(len(a),16),*side[::-1]])
def split(codes):
    n=len(codes);start=16
    a=codes[:,:16].reshape(n,1,1,16)
    details={}
    for l in LEVELS[::-1]:
        k=H//l;d=32 if l==4 else 48
        details[l]=codes[:,start:start+k*k*d].reshape(n,k,k,d)
        start+=k*k*d
    assert start==M
    return a,details
def step(a,d,s,l):
    y=np.concatenate([a,d],axis=-1)@s['p%d'%l].T+s['m%d'%l]
    return ungroup(y)
def inverse(codes,s):
    a,details=split(codes)
    for l in LEVELS[::-1]:
        a=step(a,details[l],s,l)
    return ungroup(a)
def cosine(x):
    return dctn(x.astype('f'),axes=(1,2),norm='ortho').reshape(len(x),-1)
def invcos(x):
    return idctn(x.reshape(len(x),H,H,3),axes=(1,2),norm='ortho')
def fitorder(v,s,name):
    mu=v.mean(0,dtype='d').astype('f')
    sig=v.std(0,dtype='d').astype('f')
    s[name+'mu']=mu;s[name+'sd']=sig
    s[name+'order']=np.argsort(-sig,kind='stable').astype('i')
def encode(x,s,name,k,sparse=False):
    v=forward(x,s) if name=='tree' else cosine(x)
    if sparse:
        v-=s[name+'mu']
        idx=np.argpartition(-abs(v),k-1,axis=1)[:,:k]
        return idx.astype('uint16'),np.take_along_axis(v,idx,axis=1)
    return None,v[:,s[name+'order'][:k]]
def decode(code,s,name):
    ix,val=code
    v=np.tile(s[name+'mu'],(len(val),1))
    if ix is None:v[:,s[name+'order'][:val.shape[1]]]=val
    else:np.put_along_axis(v,ix,val+np.take_along_axis(v,ix,axis=1),axis=1)
    return inverse(v,s) if name=='tree' else invcos(v)
def out(x):return np.clip(np.rint(x),0,255).astype('uint8')
def grid(x,cols):return np.vstack([np.hstack(x[i:i+cols]) for i in range(0,len(x),cols)])
def save(path,x):assert cv2.imwrite(str(path),x[:,:,::-1])
