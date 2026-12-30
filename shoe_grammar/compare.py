"""Repeat the same target and donor draw with flat, learned and null dictionaries."""
import numpy as np
import json
from pathlib import Path
from generate import groups,draw,iou
from codec import encode

def compare():
    data=np.load('masks.npz')
    train=data['split']<8
    rows=np.load('disks.npy')[train]
    masks=np.unpackbits(data['bits'][train],axis=2).astype(bool)
    cluster=groups(masks)
    valid=np.where(np.bincount(cluster)[cluster]>=20)[0]
    rng=np.random.default_rng(8407)
    books={'flat':[]}
    for name in ('grammar','shuffled'):
        books[name]=json.loads(Path(name+'.json').read_text())
    measurements={k:[] for k in books}
    for i in rng.choice(valid,128):
        members=np.flatnonzero(cluster==cluster[i])
        seed=int(rng.integers(1<<32))
        reference=None
        for key,rules in books.items():
            code,pred,_,target=draw(members,rows,masks,rules,np.random.default_rng(seed))
            if reference is not None:assert np.array_equal(target,reference)
            reference=target
            measurements[key].append([iou(pred,target),len(code),len(encode(code))+int(key!='flat')])
    result={}
    for k,v in measurements.items():
        result[k]=dict(zip(['target_iou','calls','bits_excluding_dictionary'],np.mean(v,0).tolist()))
    print(result)
    Path('comparison.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':compare()
