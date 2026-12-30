"""Restore large, deterministic output arrays locally from the fitted models."""
import argparse
from pathlib import Path
import tempfile
import numpy as np

def save(path,**arrays):
    if path.exists():
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as f:
        np.savez_compressed(f,**arrays)
    Path(f.name).replace(path)

def patches():
    from round5.synthesize import arms,root,sample,sample_seed
    for arm in arms:
        target=root/arm/'draws.npz'
        if not target.exists():
            with np.load(root/arm/'prior.npz') as p:
                draws=np.stack([sample(w,16,sample_seed(k)) for k,w in zip(p['keys'],p['weights'])])
                save(target,keys=p['keys'],imgs=draws)

def controls():
    from round7 import editor,holdout
    from round7.context import D
    # Direct temporary copies of reports and preview sheets away from the tracked results.
    for module,name in [(editor,'draws.npz'),(holdout,'fresh.npz')]:
        dest=D/name
        if dest.exists():continue
        state=editor.load()
        original=module.D,module.load
        try:
            with tempfile.TemporaryDirectory(dir=D) as folder:
                module.D=Path(folder)
                module.load=lambda:state
                (module.D/'work').mkdir()
                module.main()
                (module.D/name).replace(dest)
        finally:
            module.D,module.load=original

def capacity():
    from round8.transform import D,forward,inverse,cosine,invcos,out,BUDGETS
    from round8.prior import synth,iid
    s=dict(np.load(D/'state.npz'))
    if not (D/'gallery.npz').exists():
        base=dict(np.load(D/'examples.npz'))
        photos=base['original']
        gallery={'original':photos}
        for name in ('tree','cos'):
            a=forward(photos,s) if name=='tree' else cosine(photos)
            ix=np.argsort(-abs(a-s[name+'mu']),axis=1)
            for k in BUDGETS:
                for sparse in (False,True):
                    j=ix[:,:k*4//6] if sparse else np.tile(s[name+'order'][:k],(len(a),1))
                    b=np.tile(s[name+'mu'],(len(a),1))
                    np.put_along_axis(b,j,np.take_along_axis(a,j,axis=1),axis=1)
                    key=name+('_indexed' if sparse else '')+'_'+str(k)
                    gallery[key]=out(inverse(b,s) if name=='tree' else invcos(b))
        gallery.update(base)
        save(D/'gallery.npz',**gallery)
    if not (D/'generated.npz').exists():
        model=dict(np.load(D/'prior.npz'))
        save(D/'generated.npz',conditional=synth(s,model,128,8077),independent=iid(s,128,8077))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('rounds',nargs='*',type=int,help='Choose 5, 6, 7, or 8. Default is all.')
    rounds=p.parse_args().rounds or [5,6,7,8]
    for k in rounds:
        if k not in (5,6,7,8):p.error('Unknown experiment')
        if k==5:patches()
        if k==7:controls()
        if k==8:capacity()
        print('Round',k,'ready',flush=True)
