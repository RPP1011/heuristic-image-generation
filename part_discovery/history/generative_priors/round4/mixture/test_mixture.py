"""Numerical checks for normalized density, orthogonality, sampling and replay."""
from round4.mixture.run import (B,D,S,C,Q,H,G,COUNT,LOG_AREA,LOW,ROOT,load,sample,bits,
    latent,whiten,unwhiten,transform,gaussian_bits)
from round4.shared import grids
from scipy.stats import multivariate_normal,chi,norm
from scipy.special import logsumexp
import numpy as np
import json

def main():
    s=load()
    a=sample(s,64,41004)
    assert a.shape==(64,S,S,C) and np.isfinite(a).all()
    assert np.array_equal(a,sample(load(),64,41004))
    assert np.isfinite(bits(s,a)).all()
    print('64 seeded samples finite and exactly replayed.')
    for matrix in B:np.testing.assert_allclose(matrix.T@matrix,np.eye(S),atol=2e-14)
    x=grids('validate')
    t=transform(x[:5])
    z=whiten(t,s['L'])
    np.testing.assert_allclose(transform(t,True),x[:5],atol=2e-12)
    np.testing.assert_allclose(unwhiten(z,s['L']),t,atol=2e-12)
    print('Orthonormal basis and both round trips checked.')
    u,logr=latent(z)
    det=np.linalg.slogdet(s['L'])[1].sum()
    jac=det+LOG_AREA.sum()+logr@COUNT
    assert len(G)==COUNT.sum() and D==Q+len(G)
    # For white Gaussian groups, radius is chi and direction uniform. Include
    # the r multiplier converting density of radius to density of log radius.
    ref=norm.logpdf(u[:,:Q]).sum(1)+(chi.logpdf(np.exp(logr),COUNT)+logr).sum(1)-jac
    np.testing.assert_allclose(-ref/D/np.log(2),gaussian_bits(s,x[:5]),atol=1e-11)
    # Compare each component against SciPy on the full joint low/log-power space.
    lhs=logsumexp([np.log(p)+multivariate_normal.logpdf(u,m,L@L.T)
                   for p,m,L in zip(s['p'],s['mean'],s['chol'])],axis=0)-jac
    np.testing.assert_allclose(-lhs/D/np.log(2),bits(s,x[:5]),atol=1e-10)
    print('Chi-to-Gaussian Jacobian identity and SciPy mixture checked.')
    ref=json.loads((ROOT/'validate.json').read_text())
    for model,v in [('mixture',bits(s,x)),('single',bits(load('single'),x)),('gaussian',gaussian_bits(s,x))]:
        np.testing.assert_allclose(v,ref[model]['per_image'],atol=1e-11)
    print('All 80 validation scores replayed for each model.')
if __name__=='__main__':main()
