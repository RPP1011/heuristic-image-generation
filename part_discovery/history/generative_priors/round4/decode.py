"""Single shared linear RGB readout for normalized 12-dimensional records."""
from round4.shared import ROOT,grids,ids
from functools import lru_cache
import numpy as np,json
def rows(z,j):
    y,x=np.divmod(j,56)
    u=(y[:,None]-2+np.arange(2)).clip(0,52)
    v=(x[:,None]-2+np.arange(2)).clip(0,52)
    return z[u[:,:,None],v[:,None,:]].reshape(-1,48)
@lru_cache(None)
def get():
    with np.load(ROOT/'decoder.npz') as f:return f['w'],f['b']
def render(z):
    w,b=get()
    tiles=rows(z,np.arange(3136))@w+b
    return tiles.reshape(56,56,3,3,3).transpose(0,2,1,3,4).reshape(168,168,3)
def byte(a):return np.rint(a).clip(0,255).astype('uint8')
def train():
    from reconstruct import tile,target,metrics
    from continuous import fit
    rng=np.random.default_rng(328)
    x=[];y=[]
    for i,z in zip(ids('discover'),grids('discover')):
        j=rng.choice(3136,384,replace=False)
        x.append(rows(z,j));y.append(tile(target(i))[j])
    w,b=fit(np.vstack(x),np.vstack(y).astype('f'))
    np.savez(ROOT/'decoder.npz',w=w,b=b)
    get.cache_clear()
    info={}
    for name in ('validate','confirm'):
        a=[metrics(byte(render(z)),target(i)) for i,z in zip(ids(name),grids(name))]
        info[name]={'mean':np.mean(a,0).tolist(),'per_image':a}
        print(name,info[name]['mean'],flush=True)
    (ROOT/'reconstruction.json').write_text(json.dumps(info))
if __name__=='__main__':train()
