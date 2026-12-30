"""Verify frozen pair archives and two exact shuffle calculations."""
from round6.relations.run import *

modes = json.loads((HERE/'modes.json').read_text())
diag = json.loads((HERE/'diagnostic.json').read_text())
with np.load(HERE/'pairs.npz') as f, np.load(HERE/'pair_scores.npz') as scores:
    for split in SPLITS:
        b,ids,conf = load(split)
        assert f[split].shape==(6,40,2) and f[split].dtype==np.int32
        for i,m in enumerate(modes):
            rows = f[split][i]
            k = min(40,diag[split]['modes'][i]['photos'])
            assert (rows[k:]==-1).all() and (rows[:k]>=0).all()
            assert (np.diff(scores[split][i,:k])<=0).all()
            a,j = rows[:k].T
            assert len(np.unique(b[a,0]))==k and np.array_equal(b[a,0],b[j,0])
            assert (ids[0,a]==ANCHOR).all()
            assert (ids[BRANCH.index(m['feature']),j]==m['word']).all()
            assert (np.abs(b[a,1:3]-b[j,1:3]).max(1)*2 >= b[a,3]+b[j,3]).all()
        print(split,'passed')
b = np.array([[0,0,0,16]]*4)
p = shuffled(b,np.array([True,True,False,False]),[0,1,1])
np.testing.assert_allclose(p,[5/6])
np.testing.assert_allclose(exact_tail(np.array([.5,.25]),1)['upper_tail'],.625)
