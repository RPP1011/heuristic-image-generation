"""Verify the fitted full and masked models and hidden-region independence."""
from round3.expand.run import ROOT,NAMES,photo,prequant,decode,predict,shell,coordinates,np,load
from round3.shared import load_case,cases,bounds,valid

def main():
    train={i for i,y,x in cases('discover')}
    assert len(train)==320
    with np.load(ROOT/'full_images.npz') as f,np.load(ROOT/'full_weights.npz') as w:
        assert np.array_equal(f['ids'],load('groups')['validate'])
        assert set(f['ids']).isdisjoint(train)
        for k in NAMES:assert f[k].shape==(80,168,168,3) and f[k].dtype==np.uint8
        src=photo(f['ids'][0]);a=decode(src,prequant(src,168),dict(w))
        for k in NAMES:np.testing.assert_allclose(f[k][0],a[k],rtol=0,atol=1)
    print('Full-frame decoder replay passed for all five variants.')
    for y in range(36,97,3):
        for x in range(36,97,3):
            iy,ix=coordinates(y,x)
            assert valid(y,x)[iy,ix].all()
    print('All 441 permitted crop origins use only fully visible descriptor footprints.')
    for split,name in [('validate','predictions'),('confirm','confirm')]:
        rows=cases(split)
        f=np.load(ROOT/(name+'.npz'))
        assert np.array_equal(f['cases'],rows)
        for k in NAMES:assert f[k].shape==(len(rows),36,36,3) and f[k].dtype==np.uint8
        for j in [0,len(rows)//2,-1]:
            i,y,x=rows[j];case=load_case(i,y,x)
            estimate=predict(case,y,x)
            assert np.array_equal(estimate,f['primary'][j])
            changed={k:a.copy() for k,a in case.items()}
            changed['rgb'][slice(*bounds(y)),slice(*bounds(x))]=0
            changed['z'][~case['valid']]=np.nan
            assert np.array_equal(shell(changed,y,x),shell(case,y,x))
            assert np.array_equal(predict(changed,y,x),estimate)
        f.close()
        print(split,'primary replay and invalid-site perturbation checks passed.')
if __name__=='__main__':main()
