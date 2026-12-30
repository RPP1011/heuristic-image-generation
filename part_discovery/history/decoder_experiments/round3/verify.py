"""Offline verification from the extracted directory, without the original image dataset."""
from round3.shared import cases
from round3.evaluate import score,R
import numpy as np,json
all_ids=[]
for split in ['discover','validate','confirm']:
    ids=set(i for i,_,_ in cases(split))
    assert ids.isdisjoint(all_ids)
    all_ids.extend(ids)
    if split=='discover':continue
    prefix='confirm_' if split=='confirm' else ''
    metrics=json.loads((R/'structure'/(prefix+'metrics.json')).read_text())
    with np.load(R/'structure'/(prefix+'tokens.npz')) as f:
        assert np.array_equal(f['cases'],cases(split))
        for k in ['primary','l0','tied','marginal']:
            assert abs(np.mean(f[k]==f['truth'])-metrics['scores'][k]['top1'])<1e-8
    for key in ['full_'+prefix+'metrics.json',('masked' if not prefix else 'confirm')+'_metrics.json']:
        m=json.loads((R/'expand'/key).read_text())
        for k,v in m['results'].items():
            assert len(v['per_case'])==len(ids)
            np.testing.assert_allclose(np.mean(v['per_case'],0),v['mean'])
    saved=json.loads((R/(split+'.json')).read_text())
    recomputed=score(split,save=False)
    np.testing.assert_array_equal(saved['cases'],recomputed['cases'])
    for k,v in saved['metrics'].items():
        np.testing.assert_allclose(v,recomputed['metrics'][k],atol=1e-5)
        np.testing.assert_allclose(saved['summary'][k]['mean'],np.mean(v,0))
assert len(all_ids)==560
print('All 560 source IDs, hidden word accuracy, full-image means and masked scores passed.')
