"""Offline archive checks. Run from the extracted root with PYTHONPATH=."""
from round6.parents import *
from round6.neighborhood.run import load as load_single,sample as draw_single
from round6.reciprocal.run import fit as fit_dense,rank
def main():
    assert len(set(sum(manifest.values(),[])))==sum(map(len,manifest.values()))==2401
    states=list((R/'models').glob('*.npz'))
    assert len(states)==10
    for path in states:
        f=np.load(path)
        assert len(set(f['selected'][:,0]))==16
        for fitkey,drawkey in [('fit','images'),('control','random')]:
            a=sample(f[fitkey],int(f['seed']))
            np.testing.assert_array_equal(a,f[drawkey])
            assert len(np.unique(a,axis=0))==16
            assert not np.array_equal(a,sample(f[fitkey],881230))
    np.testing.assert_array_equal(draw_single(load_single()),np.load(R/'neighborhood/samples.npz')['images'])
    dense=fit_dense(np.load(R/'reciprocal/train_pool.npy'))
    for split in splits:
        actual=rank(dense,np.load(R/'reciprocal'/f'{split}_pool.npy'))[0]
        np.testing.assert_array_equal(actual,np.load(R/'reciprocal/pairs.npz')[split])
    metrics=json.loads((R/'metrics.json').read_text())
    for split,d in json.loads((R/'audit.json').read_text()).items():
        for key,rows in d.items():
            assert len({r['photo'] for r in rows})==len(rows)<=25
            assert all(r['photo'] in manifest[split] and r['hit']==(r['best_min_iou']>=.2) for r in rows)
            assert metrics[split][key]==dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in ['hit','one','mid']})
    print('Exact replay of 320 paired and control draws and 96 single-site draws. Dense rankings, split separation and audit totals passed.')
if __name__=='__main__':main()
