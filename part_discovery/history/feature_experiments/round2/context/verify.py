"""Validate geometry, calibration scope and saved peaks without reading any test labels."""
from context import HERE, XY, METHODS, np, json, load, tied_projection, D
from trace_pairs import explain

def main():
    p=json.loads((HERE/'predictions.json').read_text())
    groups=load('groups')
    blind=json.loads((HERE.parent/'blind.json').read_text())
    evaluate=groups['cars']+groups['reserve']+groups['bikes']+blind
    assert len(p)==len(evaluate)==len(set(evaluate))
    assert {str(i) for i in evaluate}==set(p)
    valid=set(map(tuple,XY))
    for row in p.values():
        assert set(row)==set(METHODS)
        for value in row.values():
            assert tuple(value[:3]) in valid and np.isfinite(value).all()
    with np.load(HERE/'weights.npz') as f:
        assert np.array_equal(f['calibration'],groups['cal'])
        assert set(f['calibration']).isdisjoint(evaluate)
        assert (f['weights'][D:,1]==0).all()
        b=f['weights'][D:,2]
        T=tied_projection()
        np.testing.assert_allclose(b,T@(T.T@b),atol=1e-10)
    errors=[]
    for i in [7713,144497,groups['bikes'][0],blind[0]]:
        for k in METHODS:
            a=explain(i,k)
            errors.append(abs(a['saved_score']-a['sum_of_terms']))
    print('Frames',len(p),'valid predictions',len(p)*len(METHODS))
    print('Verified decompositions',len(errors),'maximum absolute error',max(errors))
if __name__=='__main__':main()
