"""Run after fitting. No semantic labels or source photographs required."""
import json
import numpy as np
from round5.context import run as r
from round5.shared import data

def test_bank():
    state=r.load()
    assert state['bank'].shape==(r.K,r.RANK)
    np.testing.assert_allclose(np.linalg.norm(state['bank'],axis=1),1.,atol=1.e-6)
    assert all(np.isfinite(v).all() for v in state.values())
    for split in ('train','name','cars','bikes'):
        x,b=data(split)
        with np.load(r.ROOT/(split+'.npz'),allow_pickle=False) as f:
            assert f['ids'].shape==f['scores'].shape==(len(x),)==(len(b),)
            assert f['ids'].dtype.kind=='i'
            assert f['scores'].dtype.kind=='f'
            assert ((0<=f['ids'])&(f['ids']<r.K)).all()
            assert np.isfinite(f['scores']).all() and abs(f['scores']).max()<=1.00001
        del x,b

def test_descriptor():
    rng=np.random.default_rng(9)
    a=rng.integers(0,256,(37,40,40),dtype=np.uint8)
    a[0]=0
    a[1]=np.arange(40)[None,:]
    a[2]=255-a[1]
    h=r.hist(a)
    np.testing.assert_allclose(h,r.reference_hist(a),rtol=1e-5,atol=3e-5)
    np.testing.assert_allclose(h[1],h[2],atol=1e-6)
    assert not h[0].any()
    assert h[1,:,0].min()>0 and not np.any(h[1,:,1:])
    assert np.isfinite(r.features(a)).all()

def test_train():
    x,b=data('train')
    state=r.load()
    with np.load(r.ROOT/'train.npz') as f:
        ids,scores=f['ids'],f['scores']
    sel=np.random.default_rng(4981).choice(len(x),1827,replace=False)
    i,s=r.assign(state,x[sel])
    np.testing.assert_array_equal(i,ids[sel])
    np.testing.assert_allclose(s,scores[sel],atol=2e-6)
    rev_i,rev_s=r.assign(state,x[sel[::-1]])
    np.testing.assert_array_equal(i,rev_i[::-1])
    np.testing.assert_allclose(s,rev_s[::-1],atol=2e-6)
    # Verify per-cluster de-duplication independently of actual photo frequencies.
    obs=np.eye(5,dtype='f')
    means=r.top_means(obs,np.array([1,1,2,3,4]),np.array([0,0,0,0,1]),
                      np.array([.9,.95,.8,.5,.7]),2,np.zeros((2,5)))
    np.testing.assert_allclose(means,np.stack([(obs[1]+obs[2])/2,obs[4]]))

def report():
    x,b=data('train')
    with np.load(r.ROOT/'train.npz',allow_pickle=False) as f:
        ids,scores=f['ids'],f['scores']
    p=b[:,0].astype('int64')
    nphotos=len(np.unique(p))
    total=np.bincount(ids,minlength=r.K)
    order=np.lexsort((-scores,ids))
    counts=np.r_[0,total.cumsum()]
    rows=[]
    for j in range(r.K):
        ix=order[counts[j]:counts[j+1]]
        first=np.sort(np.unique(p[ix],return_index=True)[1])
        m=min(64,len(first))
        rows.append(dict(id=j,windows=len(ix),photos=len(first),
                         distinct_photos_in_top64=len(np.unique(p[ix[:64]])),
                         mean_score_top64_distinct=float(scores[ix[first[:m]]].mean())))
    doc=dict(training_windows=len(x),training_photos=nphotos,clusters=rows)
    (r.ROOT/'recurrence.json').write_text(json.dumps(doc,indent=2)+'\n')
    for k in rows[0]:
        print(k,np.quantile([row[k] for row in rows],[0,.5,1]))

if __name__=='__main__':
    test_descriptor()
    test_train()
    test_bank()
    report()
    print('Passed')
