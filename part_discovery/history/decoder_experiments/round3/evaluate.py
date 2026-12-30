"""Matched evaluation of masked completion with independent raw-pixel controls."""
from pathlib import Path
from round3.shared import cases,load_case,source,target,encode,bounds,hidden,valid
from reconstruct import metrics
from scipy.fft import dstn,idstn
import json,numpy as np,cv2,sys
R=Path('round3')
branches=['structure','appearance','expand']
def harmonic(case,y,x):
    # Solve discrete Laplace's equation with 4-neighbor Dirichlet boundary.
    r=case['rgb'];a,b=bounds(y);c,d=bounds(x)
    h,w=b-a,d-c
    rhs=np.zeros((h,w,3),'d')
    rhs[0]+=r[a-1,c:d];rhs[-1]+=r[b,c:d]
    rhs[:,0]+=r[a:b,c-1];rhs[:,-1]+=r[a:b,d]
    eig=lambda n:2-2*np.cos(np.arange(1,n+1)*np.pi/(n+1))
    opt=dict(type=1,axes=(0,1),norm='ortho')
    fill=idstn(dstn(rhs,**opt)/(eig(h)[:,None]+eig(w)[None,:])[...,None],**opt)
    out=r.astype('uint8')
    out[a:b,c:d]=np.rint(fill).clip(0,255).astype('uint8')
    return cv2.resize(out,(168,168),interpolation=cv2.INTER_AREA)[y:y+36,x:x+36]
def control(split):
    rows=cases(split)
    preds=[]; truths=[]; means=[]
    for j,(i,y,x) in enumerate(rows):
        case=load_case(i,y,x)
        pred=harmonic(case,y,x)
        preds.append(pred)
        truths.append(target(i)[y:y+36,x:x+36])
        means.append(np.broadcast_to(pred.mean((0,1)).round().astype('uint8'),pred.shape))
        if j<4:
            # Perturb the whole unavailable rectangle before masking and require identical model inputs.
            rgb=source(i).copy();s=rgb[slice(*bounds(y)),slice(*bounds(x))]
            s[:]=np.random.default_rng(i).integers(0,256,s.shape)
            check=encode(rgb,y,x)
            for k,v in check.items():np.testing.assert_array_equal(case[k],v)
            for k,f in [('a','valid'),('b','valid_b')]:
                with np.load(f'cache/{i}.npz') as clean:np.testing.assert_array_equal(case[k][case[f]],clean[k+'168'][case[f]])
            assert not (valid(y,x)&hidden(y,x)).any()
    np.savez_compressed(R/'work'/f'control_{split}.npz',cases=rows,harmonic=preds,flat=means,truth=truths)
    print(split,'harmonic',np.mean([metrics(v,t) for v,t in zip(preds,truths)],0),flush=True)
def compare(v,ref):
    diff=v[:,0]-ref[:,0]
    rng=np.random.default_rng(957)
    lo,hi=np.quantile(np.mean(diff[rng.integers(len(diff),size=(10000,len(diff)))],1),[.025,.975])
    return dict(delta=float(diff.mean()),interval=[lo,hi],wins=int((diff>0).sum()))
def predict(split,name):
    import importlib
    mod=importlib.import_module('round3.'+name+'.run')
    rows=cases(split)
    p=np.stack([mod.predict(load_case(i,y,x),y,x) for i,y,x in rows])
    assert p.shape==(len(rows),36,36,3) and p.dtype==np.uint8
    if split=='validate':
        with np.load(R/name/'predictions.npz') as f:np.testing.assert_array_equal(p,f['primary'])
    else:
        with np.load(R/name/'confirm.npz') as f:np.testing.assert_array_equal(p,f['primary'])
    print(split,name,'OK',flush=True)
def score(split,save=True):
    rows=cases(split)
    with np.load(R/'work'/f'control_{split}.npz') as ar:
        truth=ar['truth']
        preds={k:ar[k] for k in ('harmonic','flat')}
    for name in branches:
        filename='predictions' if split=='validate' else split
        with np.load(R/name/(filename+'.npz')) as f:
            np.testing.assert_array_equal(f['cases'],rows)
            for k in f.files:
                if f[k].shape==truth.shape:
                    assert f[k].dtype==np.uint8
                    preds[name+('' if k=='primary' else '_'+k)]=f[k]
    allmetrics={k:np.array([metrics(img,ref) for img,ref in zip(v,truth)]) for k,v in preds.items()}
    output={'cases':rows,'columns':['PSNR RGB','SSIM luma','MAE luma'],'summary':{},'metrics':{}}
    for k,a in allmetrics.items():
        output['summary'][k]=dict(mean=a.mean(0).tolist(),vs_harmonic=compare(a,allmetrics['harmonic']))
        output['metrics'][k]=a.tolist()
        if save:print(k,np.round(a.mean(0),4),output['summary'][k]['vs_harmonic'])
    if save:(R/(split+'.json')).write_text(json.dumps(output,indent=1))
    return output
if __name__=='__main__':
    if sys.argv[1]=='control':
        for split in ('validate','confirm'):control(split)
    elif sys.argv[1]=='predict':
        for split in ('validate','confirm'):
            for name in sys.argv[2:] or branches:predict(split,name)
    elif sys.argv[1]=='score':
        for split in ('validate','confirm'):score(split)
