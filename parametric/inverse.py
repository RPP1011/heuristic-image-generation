"""Infer four continuous controls from an observed, parsed stroke."""
from scipy.optimize import least_squares
import numpy as np

def infer(pen,j,args,motion,transform):
    op=pen.ops[j]
    steps=args[0]
    n=len(steps)
    shift=np.array([v[:2] for v in steps])+8*np.array(op['offset'])
    target=np.cumsum(shift[:,0]+1j*shift[:,1])
    radii=np.array([2*op['head']+1+v[2] for v in steps])
    avg=2*op['head']+1.5
    modes=np.array(op['modes'])
    prior=np.array([0.,0.,motion['turn'],motion['taper']])
    def residual(x):
        v=np.array(op['step'])+x[:2]@modes
        step=complex(*v)
        angle,scale=x[2:] if transform else (0.,1.)
        delta=step*(scale*np.exp(1j*np.deg2rad(angle)))**np.arange(n)
        err=np.cumsum(delta)-target
        return np.concatenate([err.real,err.imag,avg*scale**np.arange(n)-radii,
                                (x-prior[:len(x)])/np.array([2,2,30,.25])[:len(x)]])
    size=4 if transform else 2
    v=least_squares(residual,prior[:size],bounds=([-3,-3,-50,.7][:size],[3,3,50,1.3][:size]),max_nfev=30).x
    return dict(axes=v[:2].round(5).tolist(),turn=round(v[2],4) if transform else 0,
                taper=round(v[3],5) if transform else 1)

def refine(score,seeds,full):
    """Search the actual raster objective with a fixed number of proposals."""
    def controls(x):
        return dict(axes=x[:2].tolist(),turn=float(x[2]),taper=float(x[3]))
    def vector(s):return np.array([*s['axes'],s['turn'],s['taper']],float)
    base=max(seeds,key=lambda s:score(**s))
    best=vector(base)
    value=score(**base)
    for h in [1,.5,.25,.125]:
        for j in ([0,1,2,3] if full else [0,1,0,1]):
            start=best.copy()
            for direction in (-1,1):
                v=start.copy()
                v[j]+=direction*h*[.5,.5,10,.08][j]
                v=np.clip(v,[-3,-3,-50,.7],[3,3,50,1.3])
                q=score(**controls(v))
                if q>value:best,value=v,q
    return controls(best)
