"""Separate category omissions in the object list from detector misses after rendering."""
import json
from pathlib import Path
from build import packed

def audit():
    targets=json.loads(Path('targets.json').read_text())
    with packed('archive') as a:
        det=json.load(a.extractfile('detections.json'))
        plans={r['key']:r['program'] for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method']=='directed'}
    rows=[]
    for k,p in sorted(plans.items()):
        for name in targets[int(k[:2])]['objects']:
            boxes=[o['box'] for o in p['objects'] if o['name']==name]
            def area(box):
                x,y,w,h=box
                return max(0,min(x+w,1024)-max(x,0))*max(0,min(y+h,1024)-max(y,0))/1024**2
            r=dict(key=k,name=name,planned=bool(boxes),area=max(map(area,boxes),default=0))
            for m in ['directed','world','fitted','predict','finish','reference']:
                r[m]=det[m+'/'+k].get(name,[0])[0]
            rows.append(r)
    def counts(records,t=.50):
        return dict(n=len(records),planned=sum(r['planned'] for r in records),
            planned_missed=sum(r['planned'] and r['directed']<t for r in records),
            absent_missed=sum(not r['planned'] and r['directed']<t for r in records),
            previous_only=sum(r['world']>=t>r['directed'] for r in records),
            directed_only=sum(r['directed']>=t>r['world'] for r in records),
            detected={m:sum(r[m]>=t for r in records) for m in ['world','finish','predict','fitted','directed','reference']})
    out=dict(thresholds={str(t):counts(rows,t) for t in (.3,.5,.7)},
             omitted=counts([r for r in rows if not r['planned']]),
             small=counts([r for r in rows if r['planned'] and r['area']<.05]),
             large=counts([r for r in rows if r['planned'] and r['area']>=.05]),
             classes={n:counts([r for r in rows if r['name']==n]) for n in sorted({r['name'] for r in rows})},
             rows=rows)
    print(out['thresholds']['0.5'],out['small'],out['large'])
    Path('subjects.json').write_text(json.dumps(out,indent=1)+'\n')

if __name__=='__main__':audit()
