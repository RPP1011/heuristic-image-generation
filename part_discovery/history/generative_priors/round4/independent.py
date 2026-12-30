"""Product of 2,809 copies of a learned 12D Gaussian."""
from round4.shared import ROOT,grids
import numpy as np
def fit(x):
    rows=x.reshape(-1,12)
    state={'mu':rows.mean(0,dtype='d'),'L':np.linalg.cholesky(np.cov(rows,rowvar=False,bias=True))}
    np.savez(ROOT/'independent.npz',**state)
    return state
def load():return dict(np.load(ROOT/'independent.npz'))
def sample(state,n,seed):
    return np.random.default_rng(seed).standard_normal((n,53,53,12))@state['L'].T+state['mu']
def bits(state,x):
    l=state['L']
    z=(x-state['mu'])@np.linalg.inv(l).T
    return (.5*(np.mean(z*z,axis=(1,2,3))+np.log(2*np.pi))+np.mean(np.log(np.diag(l))))/np.log(2)
if __name__=='__main__':fit(grids('discover'))
