"""Audit the source of the local detail operation and reuse across different seeds."""
from build import packed
from collections import Counter
from pathlib import Path
import json,numpy as np

def analyze():
    with packed('archive') as f:
        programs={r['key']:r['program']['objects'] for r in map(json.loads,f.extractfile('traces.jsonl')) if r['method']=='inlay'}
    carriers=Counter()
    counts=Counter()
    peak=[];fixed=[];same_assembly=0;matched=0;used=set()
    def shape(o):
        return o['category'],o['photo']['view']
    def recipe(o):
        return tuple(op['source'] for op in o['regions']['ops'])
    for key,objects in sorted(programs.items()):
        for i,o in enumerate(objects):
            if not o.get('regions'):continue
            carrier=shape(o)
            carriers[carrier]+=1
            counts[carrier,recipe(o)]+=1
            weights=Counter()
            for op in o['regions']['ops']:
                weights[op['source']]+=op['pixels']
                used.add(o['photo']['sources'][op['source']]['image'])
            peak.append(max(weights.values())/o['regions']['area'])
        if key.endswith('0'):
            for a,b in zip(objects,programs[key[:-1]+'1']):
                if not a.get('regions') or not b.get('regions') or a['category']!=b['category']:continue
                matched+=1
                if shape(a)!=shape(b):continue
                same_assembly+=int(recipe(a)==recipe(b))
                fixed.append(sum(op['pixels'] for op,v in zip(a['regions']['ops'],b['regions']['ops'])
                                 if op['source']!=v['source'])/a['regions']['area'])
    return dict(layers=len(peak),distinct_views=len(carriers),recipes=len(counts),detail_sources=len(used),
                dominant_source_area=np.percentile(peak,[0,50,95,100]).tolist(),single_source=sum(x==1 for x in peak),
                matched_between_seeds=matched,same_view=len(fixed),same_detail_choices=same_assembly,
                changed_area_same_view=np.percentile(fixed,[0,50,95,100]).tolist() if fixed else [])
if __name__=='__main__':
    text=json.dumps(analyze(),indent=2)
    print(text)
    Path('mix.json').write_text(text+'\n')
