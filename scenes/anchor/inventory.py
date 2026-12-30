"""How often does the program even request the named COCO classes?"""
import json
from pathlib import Path
from build import packed
from collections import Counter

ALIASES={'motorbike':'motorcycle','television':'tv','tennis racquet':'tennis racket',
         'table':'dining table','teddy-bear':'teddy bear','house plant':'potted plant',
         'sailboat':'boat','necktie':'tie','wine bottle':'bottle','soccer ball':'sports ball',
         'purse':'handbag','plane':'airplane','sofa':'couch','bike':'bicycle',
         'phone':'cell phone','doughnut':'donut','fridge':'refrigerator'}
def read(name):return json.loads(Path(name+'.json').read_text())
def main():
    with packed('archive') as a:
        base={r['key']:[o['name'] for o in r['program']['objects']]
              for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method']=='anchor'}
    literal={k:[name for term,name in v['subjects']] for k,v in read('subjects').items()}
    scores=read('presence')
    targets=read('targets')
    for m,objects in [('anchor',base),('literal',literal)]:
        contingency=Counter()
        full=multi=0
        missing=Counter()
        for i,t in targets.items():
            for j in (0,1):
                k=i+'-'+str(j)
                want=set(t['wanted'].values())
                have={ALIASES.get(name,name) for name in objects[k]}
                missing.update(want-have)
                full+=want<=have
                multi+=len(want)>1 and want<=have
                for name in want:
                    contingency[(name in have,scores[m+'/'+k+'.png'][name]>=.5)]+=1
        print(m,'complete plans',full,'multi',multi,'(named in plan, detected)',dict(contingency))
        print('Missing from foreground',missing)
if __name__=='__main__':main()
