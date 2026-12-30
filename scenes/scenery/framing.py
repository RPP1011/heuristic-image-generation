"""Exploratory audit of framing, conditional on detection in both outputs."""
from build import packed
from analyze import TARGETS
from pathlib import Path
import json
import numpy as np
def area(box):
    x,y,r,b=box
    return (r-x)*(b-y)/(1024*1024)
def main():
    with packed('archive') as f:
        det=json.load(f.extractfile('detections.json'))
        plans={r['key']:r['program'] for r in map(json.loads,f.extractfile('traces.jsonl')) if r['method']=='seam'}
    out={}
    for method in ['vector','seam']:
        matches=[]
        for i in range(32):
            label=TARGETS[i//2]
            for j in range(2):
                key=f'{i:02d}-{j}'
                a,b=[det[m+'/'+key].get(label,[0]) for m in (method,'reference')]
                if min(a[0],b[0])<.5:continue
                x,y=area(a[1:]),area(b[1:])
                matches.append(dict(key=key,label=label,area=x,reference=y,ratio=x/y))
        out[method]=dict(matched=len(matches),larger=sum(r['ratio']>1 for r in matches),
            subject_pairs=len({int(r['key'][:2])//2 for r in matches}),
            medians={k:float(np.median([r[k] for r in matches])) for k in ('area','reference','ratio')},
            rows=matches)
    planned=[]
    for i in range(32):
        for j in range(2):
            key=f'{i:02d}-{j}'
            objs=plans[key]['objects']
            if len(objs)!=1 or objs[0]['name']!=TARGETS[i//2]:continue
            w,h=objs[0]['box'][2:]
            planned.append(max(w,h)/1024)
    out['single_plans']=dict(n=len(planned),at_least_80_percent=sum(a>=.80 for a in planned))
    Path('framing.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in out.items():print(k,{a:b for a,b in v.items() if a!='rows'})
if __name__=='__main__':main()
