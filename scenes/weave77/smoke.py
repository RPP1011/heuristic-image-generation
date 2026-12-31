"""Tiny integration checks for the geometry and masks of each treatment."""
from weave import *
from plan import read,sha
from stream import encode
import sys
for q in [read('natural')[2],read('natural')[37],read('holdout')[0]]:
    alphas=None
    for m in METHODS:
        e=engine(m)
        p=e.plan(q['text'],q['seeds'][0])
        z=e.render(p)
        assert z.shape==(1024,1024,3) and z.dtype==np.uint8
        print(m,sha(encode(z))[:10],[(r['kind'],r.get('coverage')) for r in p['layers']],flush=True)
        if m=='joint':continue
        got=[r.get('alpha71') for r in p['layers']]
        if alphas is None:alphas=got
        assert got==alphas
assert not any(m in sys.modules for m in ('torch','open_clip','diffusers'))
print('SMOKE')
