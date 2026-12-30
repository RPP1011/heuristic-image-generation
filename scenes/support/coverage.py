"""Where do named objects disappear? This audit uses recorded plans and final-image predictions only."""
from collections import Counter
import json
from pathlib import Path
from build import packed

def examine(prefix):
    labels=json.loads(Path(prefix+'prompts.json').read_text())[:32]
    with packed(prefix+'archive') as f:
        plans={(r['method'],r['key']):r['program'] for r in map(json.loads,f.extractfile('traces.jsonl'))}
        detections=json.load(f.extractfile('detections.json'))
    counts={}
    for i,p in enumerate(labels):
        for j in (0,1):
            key=f'{i:02d}-{j}'
            pair=p['label'],p['target']
            current=plans['contact',key]
            op=current['support']
            names=[o['name'] for o in current['objects']]
            present=all(n in names for n in pair)
            subset='enabled' if op['active'] else 'disabled'
            if op['active']:
                assert (names[op['s']],names[op['t']])==pair
            for group in [p['relation'],p['relation']+'_'+subset]:
                c=counts.setdefault(group,Counter())
                c['draws']+=1
                c['both_planned']+=present
                c['more_than_two']+=len(names)>2
                c['enabled']+=int(op['active'])
                for m in ('contact','camera','reference'):
                    d=detections[m+'/'+key]
                    a,b=[d.get(n,[0])[0]>=.5 for n in pair]
                    for suffix,value in [('subject',a),('surface',b),('both',a and b)]:
                        c[m+'_'+suffix]+=value
    return counts
if __name__=='__main__':
    result={'controlled':examine(''),'observed':examine('observed/')}
    print(json.dumps(result,indent=2))
