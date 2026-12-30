"""Post-hoc equal-density diagnostic on held-out feature grids. These are conditional examples."""
from round4.shared import ROOT,grids,ids
from round4.decode import render,byte
import numpy as np,json,sys,importlib

def mixture(m,s,x,rng):
    z=m.whiten(m.transform(x),s['L'])
    high=z[:,m.H].reshape(len(z),-1)
    g=rng.standard_normal(high.shape)
    g*=(m.radius(high)/m.radius(g))[:,m.G]
    z[:,m.H]=g.reshape(len(z),-1,12)
    return m.transform(m.unwhiten(z,s['L']),True)

def ar(m,s,x,rng):
    z,_=m.whiten(s,m.prepare(x))
    for r in (slice(0,10),slice(10,12)):
        w=z[...,r]
        t=rng.standard_normal(w.shape)
        w[:]=t*np.linalg.norm(w,axis=-1,keepdims=True)/np.linalg.norm(t,axis=-1,keepdims=True)
    mats=m.factors(s)
    a=np.empty_like(z)
    for j,(k,p) in enumerate(m.structure()[1]):
        coef,l,_,_=mats[k]
        a[:,j]=z[:,j]@l
        if len(p):a[:,j]+=a[:,p].reshape(len(x),-1)@coef
    return (a+s['mean'])[:,:,m.RESTORE].reshape(x.shape)

def check(name):
    m=importlib.import_module('round4.'+name+'.run')
    s=m.load()
    x=grids('validate').astype('d')
    y=globals()[name](m,s,x,np.random.default_rng(4493))
    a=m.bits(s,x);b=m.bits(s,y)
    assert np.isfinite(y).all()
    render_y=np.stack([byte(render(p)) for p in y])
    render_x=np.stack([byte(render(p)) for p in x])
    err=np.mean(np.abs(render_y.astype('d')-render_x),axis=(1,2,3))
    out={'ids':ids('validate'),'original':a.tolist(),'scrambled':b.tolist(),
         'max_diff':float(abs(a-b).max()),'mae_mean':float(err.mean()),'mae':err.tolist()}
    print(name,'max difference',out['max_diff'],'RGB MAE',err.mean(),flush=True)
    (ROOT/(name+'_scramble.json')).write_text(json.dumps(out))
    np.savez_compressed(ROOT/(name+'_scramble.npz'),rgb=render_y[:12])
    assert out['max_diff']<1.e-7
if __name__=='__main__':
    for key in sys.argv[1:] or ['mixture','ar']:check(key)
