"""No source photos needed. Tests use the frozen conditional density."""
from round4.ar.run import (load, prepare, whiten, sample, scores, structure, context_neighbors,
                           D,S,energy,context,gate)
import numpy as np

def checks():
    st=load()
    for name in ('mix0','mix1'):
        assert np.all(st[name]>0)
        np.testing.assert_allclose(st[name][:,0].sum(1),1)
    for i,((_,p),(h,w)) in enumerate(zip(structure()[1],context_neighbors())):
        assert (p<i).all() and (h<i).all()
        if i: np.testing.assert_allclose(w.sum(),1)
    x,z=sample(st,3,12,trace=True)
    assert np.array_equal(x,sample(st,3,12))
    z2,ld=whiten(st,prepare(x))
    np.testing.assert_allclose(z,z2,atol=1.e-8,rtol=1.e-9)
    # Recompute the joint using ordinary PDFs only on these typical draws.
    e=energy(z)
    ctx=context(e)
    nll=np.full(len(z),ld)
    for l,d in enumerate((10,2)):
        idx=gate(st,ctx,l,e[...,0])
        idx[:,0]=-1
        table=st['mix'+str(l)][idx]
        p,v=table[...,0,:],table[...,1,:]
        pdf=(p*(2*np.pi*v)**(-.5*d)*np.exp(-.5*d*e[...,l,None]/v)).sum(2)
        nll-=np.log(pdf).sum(1)
    np.testing.assert_allclose(nll/(D*S*np.log(2)),scores(st,x)[:,0],atol=1.e-9)
    x[:,-1,-1,:]+=1
    changed,_=whiten(st,prepare(x))
    assert np.array_equal(changed[:,:-1],z2[:,:-1])
    assert np.array_equal(context(energy(changed)),context(energy(z2)))
    print('passed')

if __name__=='__main__':checks()
