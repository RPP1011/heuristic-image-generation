"""Prediction parity, symmetry and leakage checks. Test labels are not needed."""
from round3.appearance.run import *
from round3.shared import valid, source, bounds
from prequant import prequant

def test():
    for y,x in itertools.product(range(36,97,3),repeat=2):
        extract({'valid':valid(y,x),'z':np.zeros((53,53,71),dtype='f')},y,x)
    ids=cases('validate')
    data=np.load(ROOT/'predictions.npz')
    assert np.array_equal(data['cases'],ids)
    for k in [*RANKS,'flat']:
        assert data[k].shape==(80,36,36,3) and data[k].dtype==np.uint8
    for j,(i,y,x) in enumerate(ids):
        a=safe_case(i,y,x)
        p={'z':a['z'].copy(),'valid':a['valid']}
        p['z'][~p['valid']]=np.nan
        assert np.array_equal(predict(p,y,x),data['primary'][j])
        if j<3:
            im=source(i).copy()
            region=im[slice(*bounds(y)),slice(*bounds(x))]
            region[:]=np.random.default_rng(i).integers(0,256,size=region.shape)
            changed={'z':prequant(im,168),'valid':valid(y,x)}
            for r,q in zip(extract(a,y,x),extract(changed,y,x)):
                assert np.array_equal(r,q)
            assert np.array_equal(predict(changed,y,x),data['primary'][j])
    rng=np.random.default_rng(83)
    a=rng.normal(size=(2,2,4,8,17))
    y=rng.normal(size=(2,12,12,3))
    for op in [(1,0,0),(0,1,0),(0,0,1)]:
        z,u=transform(a,y,*op)
        z,u=transform(z.reshape(a.shape),u.reshape(y.shape),*op)
        assert np.array_equal(z.reshape(a.shape),a) and np.array_equal(u.reshape(y.shape),y)
    log('Passed all 441 valid-ring locations, 80 invalid-site poison and replay checks, three hidden-source replacement tests and three symmetry involutions.')
if __name__=='__main__':test()
