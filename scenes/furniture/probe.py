"""Diagnostic only. Can silhouette or aspect ratio recover the originating class?"""
from learn import read,raster,score
from prompts import VOCAB
import json
import numpy as np
from pathlib import Path

def main():
    held={p['image'] for p in json.loads(Path('prompts.json').read_text())}
    data=read('train',held,True)
    valid=read('val',held,True)
    n=min(len(row[0]) for row in data.values())
    def stack(bank,key,limit=None):return np.concatenate([np.array(v[key])[:limit] for v in bank.values()])
    images=stack(data,0,n)
    aspects=stack(data,1,n)
    labels=np.repeat(np.arange(5),n)
    query=stack(valid,0)
    ratios=stack(valid,1)
    ids=stack(valid,2)
    assert not set(ids)&(set(stack(data,2,n))|held)
    gold=np.concatenate([np.full(len(v[0]),i) for i,v in enumerate(valid.values())])
    db=json.loads(Path('furniture.json').read_text())
    output={'order':list(VOCAB),'train_per_class':n,'validation_instances':len(ids),
            'validation_images':len(set(ids)),'scores':{}}
    preds={}
    def tally(name,p):
        correct=gold==p
        preds[name]=correct.astype(float)
        matrix=np.zeros((5,5),int)
        np.add.at(matrix,(gold,p),1)
        recall=matrix.diagonal()/matrix.sum(1)
        output['scores'][name]=dict(macro_recall=float(np.mean(recall)),matrix=matrix.tolist())
    def knn(name,distance):
        near=np.argsort(distance,kind='stable')[:,:15]
        weights=np.exp(-distance[np.arange(len(query))[:,None],near]*4)
        votes=(np.eye(5)[labels[near]]*weights[:,:,None]).sum(1)
        tally(name,votes.argmax(1))
    da=np.abs(ratios[:,None]-aspects)
    ds=1-score(query,images)
    knn('shape',ds)
    knn('aspect',da)
    knn('combined',ds+.35*da)
    for prefix in ('','distinct/'):
        library=np.stack([raster(row['parameters']) for name in VOCAB for row in db[prefix+name]])
        sim=score(query,library).reshape(len(query),5,8).max(2)
        tally(prefix+'programs',sim.argmax(1))
    rng=np.random.default_rng(987531)
    delta=preds['combined']-preds['shape']
    _,idx=np.unique(ids,return_inverse=True)
    changes=[]
    for _ in range(5000):
        w=np.bincount(rng.integers(idx.max()+1,size=idx.max()+1),minlength=idx.max()+1)[idx]
        changes.append((np.bincount(gold,weights=w*delta)/np.bincount(gold,weights=w)).mean())
    output['combined_minus_shape']=np.percentile(changes,[2.5,97.5]).tolist()
    Path('probe.json').write_text(json.dumps(output,indent=2)+'\n')
    print({k:v['macro_recall'] for k,v in output['scores'].items()})
if __name__=='__main__':main()
