"""Test exact disk recovery and same-budget reconstruction on new product IDs."""
import json
import numpy as np
from pathlib import Path
from codec import best,unpack,dictionary,decode,original,encode,cost
from grammar import expand

Y,X=np.ogrid[:64,:64]
def render(disks):
    image=np.zeros((64,64),bool)
    for r,x,y in disks:
        image|=(X-x)**2+(Y-y)**2<=(r+1)**2
    return image

def iou(a,b):
    return float((a&b).sum()/(a|b).sum())

def evaluate(split=9):
    db=np.load('masks.npz')
    idx=db['split']==split
    masks=np.unpackbits(db['bits'][idx],axis=2).astype(bool)
    rows=np.load('disks.npy')[idx]
    books=[unpack(dictionary(json.loads(Path(name+'.json').read_text()))) for name in ['grammar','shuffled']]
    summary={'products':len(rows),'dictionary_bits':[len(dictionary(b)) for b in books]}
    stats=[]
    for mask,row in zip(masks,rows):
        plain=original(row)
        disks=[tuple(d) for d in row.tolist() if d[0]>=0]
        raw=len(encode(plain))
        counts=[]
        for rules in books:
            roots,bits=best(row,rules)
            assert sorted(disks)==decode(bits,rules)
            counts.append(len(bits))
        # Re-spend the first book's bit cost on the strongest prefix of
        # the original gain-ranked disk list. This baseline omits book overhead.
        m=max(0,(counts[0]-7)//16)
        stats.append([raw,*counts,iou(mask,render(disks)),iou(mask,render(disks[:m]))])
    a=np.array(stats)
    summary.update(dict(zip(['flat_bits','grammar_bits','shuffled_bits','iou','flat_budget_iou'],a.mean(0).tolist())))
    summary['net_saved_percent']=[100*(1-(a[:,i+1].sum()+b)/a[:,0].sum()) for i,b in enumerate(summary['dictionary_bits'])]
    rng=np.random.default_rng(218)
    k=rng.integers(len(a),size=(2000,len(a)))
    summary['mean_advantage_vs_shuffled_95ci_bits']=np.percentile((a[:,2]-a[:,1])[k].mean(1),[2.5,97.5]).tolist()
    print(summary,flush=True)
    Path(f'results_{split}.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    evaluate(8)
    evaluate(9)
