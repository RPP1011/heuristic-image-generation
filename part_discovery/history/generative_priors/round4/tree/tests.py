"""Tests of the frozen model, without source data."""
import numpy as np
from scipy.stats import multivariate_normal
from round4.tree import run as m


def test_order():
    known = np.zeros(53**2, bool)
    known[m.ROOT] = True
    for q, p, edge in m.stages():
        assert len(np.unique(q)) == len(q) == len(p) == len(edge)
        assert np.all((0 <= p) & (p < known.size))
        assert known[p].all()
        assert not known[q].any()
        known[q] = True
    assert known.all()


def test_components():
    state = m.load()
    rng = np.random.default_rng(94)
    for key, w in state.items():
        if 'w' not in key:
            continue
        mu = state['root_mu'] if key == 'root_w' else None
        L = state[key.replace('w','L')]
        np.testing.assert_allclose(w.sum(), 1)
        assert (w>0).all() and np.all(np.diagonal(L, axis1=1, axis2=2)>0)
        assert np.array_equal(L,np.tril(L))
        if key in ('root_w','11w0','3w1'):
            x = rng.standard_normal((4,L.shape[-1]))
            expected = [np.log(w[j])+multivariate_normal.logpdf(
                x, mean=None if mu is None else mu[j],cov=A@A.T) for j,A in enumerate(L)]
            np.testing.assert_allclose(m.logcomponents(x,w,L,mu),np.stack(expected,1),
                                       rtol=1e-7,atol=1e-7)


def test_unit_gaussian():
    # With zero readouts and identity covariances the entire model must
    # equal an iid unit Gaussian, regardless of gates and mixture weights.
    state = m.load()
    for key, value in state.items():
        if key.endswith('W') or key == 'root_mu':
            value.fill(0.)
        elif 'L' in key or key.endswith('simple'):
            value[:] = np.eye(value.shape[-1])
    x = np.random.default_rng(32).normal(size=(3,53,53,12))
    exact = .5*(np.mean(x*x,(1,2,3))+np.log(2*np.pi))/np.log(2)
    for simple in (True,False):
        np.testing.assert_allclose(m.bits(state,x,simple),exact,rtol=1e-12)


def test_sample():
    state = m.load()
    z = m.sample(state,64,41004)
    assert z.shape == (64,53,53,12) and np.isfinite(z).all()
    np.testing.assert_array_equal(z,m.sample(m.load(),64,41004))
    ll = m.bits(state,z)
    assert ll.shape == (64,) and np.isfinite(ll).all()
    np.testing.assert_allclose(ll[:1],m.bits(state,z[:1]),rtol=1e-10)


if __name__ == '__main__':
    for test in (test_order,test_components,test_unit_gaussian,test_sample):
        test()
        print(test.__name__,'passed')
