"""No photos required. Confirm independent replay from archived coefficients and audit splits."""
from round8.transform import *
from round8.prior import synth,iid
def main():
    s=dict(np.load(D/'state.npz'));m=dict(np.load(D/'prior.npz'))
    gal=dict(np.load(D/'gallery.npz'));src=gal['original']
    rows=json.loads((D/'collection.json').read_text())
    assert len(set(r['sha256'] for r in rows))==len(rows)==2304
    assert len(set(r['id'] for r in rows))==len(rows)
    for name in ('tree','cos'):
        for k in BUDGETS:
            for sparse in (False,True):
                n=k*4//6 if sparse else k
                ix,val=encode(src,s,name,n,sparse)
                assert (0 if ix is None else ix.nbytes)+val.nbytes<=4*k*len(src)
                recon=out(decode((ix,val),s,name))
                ref=gal[name+('_indexed' if sparse else '')+'_'+str(k)]
                diff=abs(recon.astype(int)-ref)
                assert diff.mean()<.005,(name,k,diff.mean())
    a=forward(src,s)
    np.testing.assert_array_equal(out(inverse(a,s)),src)
    # Test completion with the excluded coefficients replaced by arbitrary noise.
    a[:,256:]=np.random.default_rng(890).normal(size=a[:,256:].shape)
    pred=synth(s,m,len(src),101,noise=0,given=a)
    assert abs(pred.astype(int)-np.load(D/'prediction.npz')['predicted']).mean()<.005
    gen=np.load(D/'generated.npz')
    for k,v in [('conditional',synth(s,m,128,8077)),('independent',iid(s,128,8077))]:
        np.testing.assert_array_equal(v,gen[k])
    print('Split and byte checks, full inverse, 24 budget comparisons, masked completion and 256 generation replays passed.')
if __name__=='__main__':main()
