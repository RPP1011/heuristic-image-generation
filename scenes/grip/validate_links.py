"""Post hoc proximity test on other validation scenes. Does not modify the generator."""
from pathlib import Path
import json,zipfile
from collections import Counter
import numpy as np
from prompts import TARGETS,manifest
from fit import GROUPS,distances,simplify
from geometry import EXPECTED

def main():
    rules=json.loads(Path('rules.json').read_text())
    excluded={p['image'] for p in manifest()}
    for d in ('external','people'):
        excluded.update(p['image'] for p in json.loads(Path('../clay',d,'prompts.json').read_text()))
    with zipfile.ZipFile('anno.zip') as z:
        people={}
        for r in json.load(z.open('annotations/person_keypoints_val2017.json'))['annotations']:
            i=r['image_id']
            if i in excluded or r['num_keypoints']<15 or min(r['bbox'][2:])<60:continue
            if not all(r['keypoints'][3*j+2] for j in [0,*range(5,17)]):continue
            if i not in people or r['area']>=people[i]['area']:people[i]=r
        val=json.load(z.open('annotations/instances_val2017.json'))
    labels={c['id']:c['name'] for c in val['categories']}
    props={}
    for r in val['annotations']:
        i=r['image_id'];name=labels[r['category_id']]
        if i not in people or r['iscrowd'] or name not in TARGETS:continue
        x,y,w,h=r['bbox'];p,q,a,b=people[i]['bbox']
        if not .012*a*b<=w*h<=6*a*b:continue
        if max(abs((x+w/2-p-a/2)/(a+w)),abs((y+h/2-q-b/2)/(b+h)))>.75:continue
        if (i,name) not in props or w*h>props[i,name][0]:props[i,name]=(w*h,r)
    rows=[]
    for (i,name),(_,r) in sorted(props.items()):
        p,q,a,b=people[i]['bbox'];k=people[i]['keypoints']
        polygons=simplify(r['segmentation'],np.array([p,q],np.float32),210/max(a,b))
        if not polygons:continue
        pose=[[round((k[3*j]-p)*210/max(a,b)),round((k[3*j+1]-q)*210/max(a,b))] for j in [0,*range(5,17)]]
        d=distances(polygons,pose)
        rows.append(dict(image=i,target=name,closest=list(GROUPS)[int(np.argmin(d))],
                         gaps=dict(zip(GROUPS,[round(v,4) for v in d]))))
    out={}
    for name in TARGETS:
        s=[r for r in rows if r['target']==name]
        choices=dict(learned=rules[name]['group'],median=list(GROUPS)[int(np.argmin(rules[name]['median']))],
                     wrist='wrist',expected=EXPECTED[name])
        out[name]=dict(n=len(s),counts=dict(Counter(r['closest'] for r in s)),choices=choices,
                       nearest={k:sum(r['closest']==j for r in s) for k,j in choices.items()},
                       near={k:sum(r['gaps'][j]<=10 for r in s) for k,j in choices.items()})
        print(name,len(s),out[name]['counts'],out[name]['nearest'])
    totals={measure:{k:sum(v[measure][k] for v in out.values()) for k in choices} for measure in ('nearest','near')}
    print(len(rows),totals)
    Path('links.json').write_text(json.dumps(dict(n=len(rows),images=len({r['image'] for r in rows}),
        totals=totals,classes=out,rows=rows),indent=1)+'\n')
if __name__=='__main__':main()
