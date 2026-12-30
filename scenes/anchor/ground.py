"""Held-out site preferences on COCO validation labels. No validation image enters inference."""
from pathlib import Path
import json,gzip,math,sys
from collections import defaultdict
import numpy as np

def measure():
    from fit import read,below
    rng=np.random.default_rng(431)
    db=json.loads(gzip.decompress(Path('surfaces.json.gz').read_bytes()))
    reader=read('val')
    next(reader)
    rows=[]
    def terms(field,model,x,y,w):
        codes=below(field,x,y,w)
        prob=np.mean([model['p'].get(str(k),.012) for k in codes])
        return np.array([math.log(.012+prob),-.5*((y-model['y'])/model['sd'])**2])
    def win(x):
        return float(.5+.5*np.sign(x))
    # Compare paired positions, each with the same width, height and category.
    for image,field,objects in reader:
        if not field.any():continue
        for name,x,y,w,h in objects:
            if w>=.9 or h>=.9 or name not in db['model']:continue
            x2=rng.uniform(w/2,1-w/2)
            y2=rng.uniform(h,.985)
            model=db['model'][name];pool=db['model']['*']
            def losses(m):
                a=terms(field,m,x,y,w)
                b=terms(field,m,x2,y2,w)
                c=terms(field,m,x2,y,w)
                d=a-b
                return [win(d[0]),win(d[1]),win(d.sum()),win((a-c)[0])]
            rows.append([image,name,*losses(pool),*losses(model)])
    Path('sites.json.gz').write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    report()
def report():
    rows=json.loads(gzip.decompress(Path('sites.json.gz').read_bytes()))
    x=np.array([r[2:] for r in rows])
    ids,index=np.unique([r[0] for r in rows],return_inverse=True)
    index=index.ravel()
    weights=np.bincount(index)
    scores=np.array([np.bincount(index,weights=v) for v in x.T]).T
    print(len(rows),'subjects',len(ids),'images')
    print('surface, height, combined, same-height surface')
    print('pooled, category',x.mean(0).round(5))
    print('same-height tie rate',np.mean(x[:,-1]==.5))
    rng=np.random.default_rng(217)
    draws=[]
    for i in range(100):
        ix=rng.integers(len(ids),size=(100,len(ids)))
        draws.append(scores[ix].sum(1)/weights[ix].sum(1)[:,None])
    d=np.concatenate(draws)
    for a,b in [(6,5),(6,2),(7,3),(4,0)]:
        print(a,'minus',b,'estimate',round(float(np.mean(x[:,a]-x[:,b])),5),
              '95% CI',np.percentile(d[:,a]-d[:,b],[2.5,97.5]).round(5))
if __name__=='__main__':{'measure':measure,'report':report}[sys.argv[1]]()
