"""Object coverage and geometry on untouched validation captions."""
import json,math,sys
from pathlib import Path
from build import packed
from analyze import METHODS,read,summary

def extract():
    from learn import rows
    labels={(p['image'],p['text']):p['index'] for p in read('prompts')[32:64]}
    targets={}
    for iid,category,text,(logspan,x,y) in rows('val'):
        key=labels.get((iid,text.strip()))
        if key is None:continue
        targets.setdefault(str(key),{})[category]=[math.exp(logspan),x,y]
    Path('targets.json').write_text(json.dumps(targets,indent=2)+'\n')

def main():
    targets=read('targets')
    with packed('archive') as ar:
        det=json.load(ar.extractfile('detections.json'))
    result=dict(prompts_with_labels=len(targets),named_boxes=sum(map(len,targets.values())))
    def box(m,k,label):
        rec=det[m+'/'+k].get(label,[0])
        if rec[0]<.5:return
        _,l,t,r,b=rec
        return max(r-l,b-t)/1024,(r+l)/2048,(t+b)/2048
    def error(m,k,label,gt):
        b=box(m,k,label)
        if b is None:return None
        return [abs(b[0]-gt[0]),math.hypot(b[1]-gt[1],b[2]-gt[2])]
    keys=[(f'{idx}-{j}',label,gt) for idx,d in targets.items() for label,gt in d.items() for j in range(2)]
    common=[row for row in keys if all(box(m,*row[:2]) for m in ('fixed','camera','reference'))]
    for m in METHODS:
        records=[error(m,*r) for r in keys]
        cols=[v for v in records if v is not None]
        result[m]=dict(detected=len(cols),possible=len(keys),
            near=sum(a<.2 and b<.2 for a,b in cols))
        if m in ('fixed','camera','reference'):
            result[m].update(matched=len(common),mae=[sum(v)/len(v) for v in zip(*(error(m,*r) for r in common))])
    def paired(base,subset,quantity):
        groups=[]
        for idx in targets:
            sample=[r for r in subset if r[0].split('-')[0]==idx]
            if not sample:continue
            def avg(m):return sum(quantity(error(m,*r)) for r in sample)/len(sample)
            groups.append(avg('camera')-avg(base))
        return dict(captions=len(groups),mean_and_ci=summary(groups))
    for m in ['fixed','reference']:
        result['camera_vs_'+m]=dict(
            near=paired(m,keys,lambda x:int(x is not None and max(x)<.2)),
            span_error=paired(m,common,lambda x:x[0]),
            center_error=paired(m,common,lambda x:x[1]))
    print(result)
    Path('natural.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    if '--extract' in sys.argv:extract()
    else:main()
