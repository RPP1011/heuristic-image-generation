"""Measure how often the scene without any planned subjects retrieves the text."""
from analyze import SETS,summary,read
from build import packed
import json
from pathlib import Path
import numpy as np
def main():
    rows=read('empty')
    with packed('archive') as f:
        data={r['key']:r for r in json.load(f.extractfile('scores.json')) if r['method']=='seam'}
        plans={r['key']:r['program'] for r in map(json.loads,f.extractfile('traces.jsonl')) if r['method']=='seam'}
        hashes={k:h for h,k in (x.decode().split() for x in f.extractfile('hashes.txt'))}
    assert [r['key'] for r in rows]==sorted(data)
    for r in rows:
        k=r['key']
        p=plans[k]
        assert [b['id'] for b in p['scenery']['path']]==r['sources']
        r['same']=r['sha256']==hashes['seam/'+k+'.png']
        if not p['objects']:
            assert r['same'] and r['rank']==data[k]['rank'] and abs(r['align']-data[k]['align'])<1e-5
    result={}
    for name,(lo,hi,n) in SETS.items():
        a=rows[lo*2:hi*2]
        b=[data[r['key']] for r in a]
        empty=np.array([r['rank']==1 for r in a])
        full=np.array([r['rank']==1 for r in b])
        same=np.array([r['same'] for r in a])
        result[name]=dict(background_top1=int(empty.sum()),full_top1=int(full.sum()),
            full_only=int((full&~empty).sum()),background_only=int((empty&~full).sum()),
            both=int((full&empty).sum()),same_png=int(same.sum()),same_top1=int((same&full).sum()),
            top1_difference=summary((full*1.-empty).reshape(n,-1).mean(1)),
            alignment_difference=summary(np.array([y['align']-x['align'] for x,y in zip(a,b)]).reshape(n,-1).mean(1)))
        if lo==0:
            margins=np.array([r['margin'] for r in a]).reshape(16,2,2)
            result[name].update(right=int((margins>0).sum()),both_right=int((margins.min(1)>0).sum()),
                                assigned=int((margins.sum(1)>0).sum()))
    print(json.dumps(result,indent=2))
    Path('control.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
