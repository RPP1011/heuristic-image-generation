"""Aggregate the isolated recognition probe. Resample categories, keeping all views together."""
from pathlib import Path
import json
import numpy as np
from analyze import summary,read

def main():
    fit=read('fit')
    scores=read('object_scores')
    hashes=read('object_hashes')
    assert set(hashes)==set(scores) and len(hashes)==1185
    names=sorted({r['category'] for r in fit.values()})
    assert len(names)==79
    table={}
    result={}
    for method in ['grid','regions','detail','remix','source']:
        by_class=[[scores[method+'/'+k] for k,r in fit.items() if r['category']==s] for s in names]
        x=np.asarray(by_class)
        assert x.shape==(79,3,2) and np.isfinite(x).all()
        assert np.all((1<=x[:,:,0])&(x[:,:,0]<=79))
        hit=x[:,:,0]==1
        table[method]=hit.mean(1)
        result[method]=dict(top_one=int(hit.sum()),median_cosine=float(np.median(x[:,:,1])))
    for a,b in [('regions','grid'),('detail','regions'),('remix','detail'),('source','detail')]:
        result[a+'_minus_'+b]=summary(table[a]-table[b])
    print(json.dumps(result,indent=2))
    Path('recognition.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
