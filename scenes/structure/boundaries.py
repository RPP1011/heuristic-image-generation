"""Exploratory per-subject analysis of part agreement and recognition at fixed geometry."""
from build import packed
from checks import read,mask
from analyze import ci
from pathlib import Path
import json
import numpy as np
def main():
    with packed('checkpoint') as f:
        atlas=json.load(f.extractfile('atlas_parts.json'))
    with packed('archive') as f:
        det=json.load(f.extractfile('detections.json'))
        plans={(r['method'],r['key']):r['program'] for r in map(json.loads,f.extractfile('traces.jsonl'))}
    prompts=read('prompts.json')
    rows=[]
    for p in prompts[:32]:
        for j in (0,1):
            key=f"{p['index']:02d}-{j}"
            for name in p['expected']:
                obj=next(o for o in plans['predicted',key]['objects'] if o['name']==name)
                view=obj['form']['view']
                prog=atlas[name][view]
                a,b=map(mask,[prog['predicted'],prog['annotated']])
                same=int(((a==b)&(a>0)).sum())
                total=int((a>0).sum()+(b>0).sum()-same)
                scores={m:float(det[m+'/'+key].get(name,[0])[0]) for m in ['whole','blind','annotated','predicted','reference']}
                rows.append(dict(key=key,pair=p['pair'],name=name,view=view,iou=same/max(1,total),scores=scores))
    def hits(r,m):return int(r['scores'][m]>=.5)
    def report(x):
        return dict(subjects=len(x),mean_iou=float(np.mean([r['iou'] for r in x])),
            hits={m:sum(hits(r,m) for r in x) for m in rows[0]['scores']},
            recovered=sum(hits(r,'annotated')*(1-hits(r,'predicted')) for r in x),
            lost=sum(hits(r,'predicted')*(1-hits(r,'annotated')) for r in x))
    result={'all':report(rows),'below_half':report([r for r in rows if r['iou']<.5]),
            'half_or_more':report([r for r in rows if r['iou']>=.5]),
            'by_name':{n:report([r for r in rows if r['name']==n]) for n in sorted({r['name'] for r in rows})}}
    print({k:v for k,v in result.items() if k!='by_name'})
    Path('boundaries.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
