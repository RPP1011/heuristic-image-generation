from denoise import *
from visual import D
rng=np.random.default_rng(122)
for k in ['w','v']:
    gram=D[k].T@D[k]
    assert abs(gram-np.diag(np.diag(gram))).max()<.001
x=rng.random((3,36,36,3),dtype='f')
assert np.array_equal(frame(tiles(x)),x)
h,p=encode(x)
np.testing.assert_allclose(p.sum(-1),1,atol=2e-6)
phi=np.sqrt(p)
val=rng.normal(size=(3,144,5)).astype('f')
scores=phi@phi.transpose(0,2,1)
np.testing.assert_allclose(attend(phi,val),(scores@val)/scores.sum(2,keepdims=True),atol=3e-6)
np.testing.assert_allclose(attend(phi,val)[:1],attend(phi[:1],val[:1]),atol=3e-6)
for name in ['photos','digits']:
    m=load(name)
    y=np.array([0,1])
    for mode in MODES:
        all_y=np.load(f"{name}/{mode}.npz")["y"]
        init=initial(m,all_y,80650391)[:24]
        a=sample(m,init,mode)[:2]
        assert a.shape==(2,36,36,3) and np.isfinite(a).all()
        b=np.load(f'{name}/{mode}.npz')['x'][:2]
        assert abs(255*a-b).max()<.51
    print(name,'passed')
