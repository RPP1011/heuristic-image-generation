"""Compare generation, density, and feature consistency for fitted non-neural priors."""
from round4.shared import ROOT,WORK,grids,ids
from round4.decode import render,byte
import numpy as np,json,cv2,sys,importlib,hashlib
from pathlib import Path
cv2.setNumThreads(1)
names=['independent','ar','tree','mixture']
seed=41004
def model(name):return importlib.import_module('round4.'+name+('' if name=='independent' else '.run'))
def nearest(z):
    # Standardized RMS coordinate distance to nearest of the 320 training grids.
    train=grids('discover').reshape(320,-1).astype('d')
    val=z.reshape(len(z),-1).astype('d')
    d=((val*val).sum(1)[:,None]+(train*train).sum(1)[None,:]-2*val@train.T)/train.shape[1]
    return np.sqrt(np.maximum(d.min(1),0))
def again(img):
    from round3.shared import prequant
    from round3.expand.run import expand
    rgb=cv2.resize(img,(192,192),interpolation=cv2.INTER_LINEAR).astype('f')
    return np.concatenate([prequant(rgb,168)[...,62:65],expand(rgb,*np.indices((53,53)))[...,:9]],-1)
def diagnostics(z):
    raw=np.stack([render(a) for a in z])
    imgs=byte(raw)
    d=dict(clip_pct=((raw<0)|(raw>255)).mean((1,2,3))*100,nearest_train=nearest(z))
    y=imgs.astype('d').mean(3)
    d['contrast']=y.std((1,2))
    for step in (1,12,48):
        dh=np.abs(y[:,:,step:]-y[:,:,:-step])
        dv=np.abs(y[:,step:,:]-y[:,:-step,:])
        d['distance_'+str(step)]=.5*(dv.mean((1,2))+dh.mean((1,2)))
    s=np.load(ROOT/'scale.npz')
    rec=(np.stack([again(a) for a in imgs])-s['mean'])/s['std']
    d['feature_cycle_rms']=np.sqrt(np.mean((rec-z)**2,(1,2,3)))
    a=z.reshape(len(z),-1).astype('d')
    d['grid_rms']=np.sqrt(np.mean(a*a,1))
    assert all(np.isfinite(v).all() for v in d.values())
    return imgs,{k:dict(mean=float(v.mean()),median=float(np.median(v)),values=v.tolist()) for k,v in d.items()}
def run(name):
    result={}
    if name=='observed':
        z=grids('validate')[:64]
    else:
        m=model(name);state=m.load()
        z=m.sample(state,64,seed)
        assert z.shape==(64,53,53,12) and np.isfinite(z).all()
        result['seed']=seed
        print(name,'sampled',z.shape,z.dtype,flush=True)
        for split in ['validate','confirm']:
            x=grids(split)
            v=np.asarray(m.bits(state,x),dtype='d')
            assert v.shape==(len(x),) and np.isfinite(v).all()
            # Splitting batches must leave the likelihood unchanged.
            np.testing.assert_allclose(m.bits(state,x[:3]),v[:3],rtol=2e-5,atol=2e-5)
            result[split]=dict(mean=v.mean(),se=v.std(ddof=1)/np.sqrt(len(v)),per_image=v.tolist())
            print(name,split,v.mean(),flush=True)
        result['self_density']=float(np.mean(m.bits(state,z)))
        replay=m.sample(m.load(),64,seed)
        np.testing.assert_allclose(z,replay,atol=1e-6,rtol=1e-6)
        result['replay_max_diff']=float(np.abs(z-replay).max())
    images,d=diagnostics(z)
    result['diagnostics']=d
    result['sha256_rgb']=hashlib.sha256(images.tobytes()).hexdigest()
    np.savez_compressed(ROOT/(name+'_images.npz'),rgb=images)
    (ROOT/(name+'_scores.json')).write_text(json.dumps(result,indent=1))
    print(name,{k:round(v['mean'],4) for k,v in d.items()},flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ['observed']+names:run(name)
