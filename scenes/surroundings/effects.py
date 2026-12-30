"""Post hoc breakdown of the aesthetic change on the original draws."""
from build import packed
from pathlib import Path
import numpy as np
import json

def main():
    with packed('archive') as ar:
        scores={(r['method'],r['key']):r for r in json.load(ar.extractfile('scores.json'))}
        plans={(r['method'],r['key']):r['program'] for r in map(json.loads,ar.extractfile('traces.jsonl'))}
    groups={}
    for m in ['fitted','directed']:
        index={}
        for j in range(96):
            for seed in (0,1):
                k=f'{j:02d}-{seed}'
                s=plans[m,k]['surfaces']
                a=scores[m,k]
                b=scores['world',k]
                c=scores['predict',k]
                d=scores['fitted',k]
                old=plans['world',k]['setting']['inside']
                tags=['all','back/'+s['back'],'base/'+s['floor'],
                    ('inside' if old else 'outside')+'_to_'+('inside' if s['inside'] else 'outside'),
                    'matched_pairs' if j<32 else 'others']
                for name in tags:
                    index.setdefault(name,[]).append([a['aesthetic']-b['aesthetic'],
                        int(a['rank']==1)-int(b['rank']==1),
                        c['aesthetic']-b['aesthetic'],d['aesthetic']-c['aesthetic'],
                        a['aesthetic']-d['aesthetic']])
        out={}
        for tag,v in sorted(index.items()):
            data=np.array(v)
            out[tag]=dict(n=len(v),aesthetic_change=float(data[:,0].mean()),
                total_change=float(data[:,0].sum()),top1_change=int(data[:,1].sum()),
                contributions=dict(zip(('surface_selection','texture','explicit_override'),
                    data[:,2:].mean(0).tolist())))
        groups[m]=out
    Path('effects.json').write_text(json.dumps(groups,indent=2)+'\n')
if __name__=='__main__':main()
