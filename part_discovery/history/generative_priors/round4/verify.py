"""Regenerate all four batches from the archive alone."""
from round4.evaluate import model,names,ROOT,seed,render,byte
import numpy as np,json,hashlib
for k in names:
    m=model(k);z=m.sample(m.load(),64,seed)
    assert z.shape==(64,53,53,12) and np.isfinite(z).all()
    imgs=np.stack([byte(render(a)) for a in z])
    gold=np.load(ROOT/(k+'_images.npz'))['rgb']
    stats=json.loads((ROOT/(k+'_scores.json')).read_text())
    assert hashlib.sha256(gold.tobytes()).hexdigest()==stats['sha256_rgb']
    np.testing.assert_allclose(imgs,gold,rtol=0,atol=1)
    print(k,'replayed 64 grids, exact RGB',np.array_equal(imgs,gold))
    for split,n in [('validate',80),('confirm',160)]:
        assert len(stats[split]['per_image'])==n
        np.testing.assert_allclose(stats[split]['mean'],np.mean(stats[split]['per_image']))
for k in ('ar','mixture'):
    data=json.loads((ROOT/(k+'_scramble.json')).read_text())
    np.testing.assert_allclose(data['original'],data['scrambled'],atol=1.e-7,rtol=0)
print('Score means and equal-density controls passed.')
