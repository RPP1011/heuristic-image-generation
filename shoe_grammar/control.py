"""Break the link between a disk's radius and position within each training shoe."""
import numpy as np,json
from pathlib import Path
from grammar import learn
if __name__=='__main__':
    rng=np.random.default_rng(224)
    train=np.load('masks.npz')['split']<8
    rows=np.load('disks.npy')[train]
    for row in rows:
        n=int((row[:,0]>=0).sum())
        rng.shuffle(row[:n,0])
    rules=learn(rows)
    Path('shuffled.json').write_text(json.dumps(rules,indent=1)+'\n')
