"""Sanity checks for the frozen vocabulary and train-only membership cache."""
import numpy as np
from round5.hierarchy import run
from round5.shared import data


def test_layout():
    assert run.LOCAL.shape == (25,16)
    assert run.GROUP.shape == (9,9)
    np.testing.assert_array_equal(run.LOCAL[0],np.arange(144).reshape(12,12)[:4,:4].ravel())
    np.testing.assert_array_equal(run.GROUP[8],np.arange(25).reshape(5,5)[2:,2:].ravel())
    np.testing.assert_array_equal(run.GROUP[4],np.arange(25).reshape(5,5)[1:4,1:4].ravel())
    np.testing.assert_allclose(run.POOL.sum(1),1,atol=1e-6)


def test_state():
    state = run.load()
    for name,k,d in [('words',160,62), ('code1',160,16), ('subparts',256,144),
                     ('code2',256,24), ('parts',384,216)]:
        m = state[name]
        assert m.shape == (k,d)
        np.testing.assert_allclose(np.linalg.norm(m,axis=1),1,atol=1.e-5)


def test_no_brightness_offset():
    state = run.load()
    x = np.random.default_rng(12).integers(0,200,size=(31,40,40),dtype='u1')
    np.testing.assert_array_equal(run.local(state,x),run.local(state,x+50))
    for a,b in zip(run.assign(state,x),run.assign(state,x+50)):
        np.testing.assert_array_equal(a,b)


def test_train_cache():
    state = run.load()
    imgs,_ = data('train')
    selected = np.r_[np.arange(513),len(imgs)-1]
    ids, scores = run.assign(state,imgs[selected])
    assert ids.shape == scores.shape == (len(selected),)
    with np.load(run.HERE/'train.npz') as cache:
        assert cache['ids'].shape == cache['scores'].shape == (len(imgs),)
        np.testing.assert_array_equal(cache['ids'][selected],ids)
        np.testing.assert_allclose(cache['scores'][selected],scores,atol=1.e-5)
    # Independent verification of nearest centroid and the confidence margin.
    u = run.parts(state,run.all_words(state,imgs[selected[:37]]))
    sim = u @ state['parts'].T
    np.testing.assert_array_equal(sim.argmax(1),ids[:37])
    highest = np.sort(sim)[:,-2:]
    np.testing.assert_allclose(1.5*highest[:,1]-.5*highest[:,0],scores[:37],atol=1.e-5)


if __name__ == '__main__':
    for test in (test_layout,test_state,test_no_brightness_offset,test_train_cache):
        test()
        print(test.__name__,'passed')
