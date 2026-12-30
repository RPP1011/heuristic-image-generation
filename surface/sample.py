"""Draw new silhouettes using the earlier program sampler, without labels."""
import sys
from contour import G,render,predict
sys.path.insert(0,str(G))
from generate import groups,draw
from grammar import expand
import json
import numpy as np

def generate(total=384,seed=89471):
    data=np.load(G/'masks.npz')
    train=data['split']<8
    rows=np.load(G/'disks.npy')[train]
    masks=np.unpackbits(data['bits'][train],axis=2).astype(bool)
    rules=json.loads((G/'grammar.json').read_text())
    group=groups(masks)
    rng=np.random.default_rng(seed)
    lookup={g:np.where(group==g)[0] for g in np.unique(group)}
    valid=np.where(np.bincount(group)[group]>=20)[0]
    ids=rng.choice(valid,total)
    samples=[draw(lookup[group[i]],rows,masks,rules,rng)[0] for i in ids]
    atoms=[[d for n in program for d in expand(n,rules)] for program in samples]
    hard=np.array([render(row) for row in atoms])
    np.savez_compressed('programs.npz',bits=np.packbits(hard,axis=2))
    model=np.load('join.npz')
    mask=predict(hard,model['tree'])>=model['t']
    np.savez_compressed('shapes.npz',bits=np.packbits(mask,axis=2))
    print('Generated',len(mask),mask.sum((1,2)).min())
    with open('all.json','w') as f:json.dump(samples,f)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=89471)
    generate(seed=parser.parse_args().seed)
