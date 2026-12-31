"""Does scene-derived placement improve detector boxes against the held-out COCO examples?"""
from plan import read,save
from manifest import METHODS
from report import interval
import numpy as np
from pathlib import Path
import json,zipfile,sys
def truth():
    with zipfile.ZipFile('anno.zip') as z:
        db=json.load(z.open('annotations/instances_val2017.json'))
    sizes={p['id']:(p['width'],p['height']) for p in db['images']}
    cats={p['id']:p['name'] for p in db['categories']}
    boxes={}
    for p in db['annotations']:
        if p['iscrowd']:continue
        i=p['image_id'];c=cats[p['category_id']]
        x,y,w,h=p['bbox'];u,v=sizes[i]
        if w*h>0:boxes.setdefault((i,c),[]).append([x/u,y/v,(x+w)/u,(y+h)/v])
    targets=read('fresh_targets')
    rows=[]
    for g in ('fresh','natural'):
        qs=read('holdout' if g=='fresh' else g)
        for q in qs:
            k=f"{q['index']:02d}"
            if g=='fresh' and k not in targets:continue
            names=q['pair'] if g=='natural' else list(targets[k]['wanted'].values())
            for name in names:
                candidates=boxes[q['image'],name]
                bb=max(candidates,key=lambda a:(a[2]-a[0])*(a[3]-a[1]))
                rows.append(dict(group=g,index=q['index'],category=name,instances=len(candidates),
                    box=np.round(bb,7).tolist(),image=q['image']))
    save('truth',rows)
def iou(a,b):
    def area(x):return np.maximum(0,x[2:]-x[:2]).prod()
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return inter/max(1.e-9,area(a)+area(b)-inter)
def report():
    rows=read('truth')
    boxes={g:read(g+'_boxes') for g in ('fresh','natural')}
    out={}
    for scope in ('fresh','new','old','all'):
        cases=[q for q in rows if scope==q['group'] or scope=='all' or q['group']=='natural' and ((scope=='new' and q['index']>=16) or (scope=='old' and q['index']<16))]
        result=out[scope]=dict(targets=len(cases),images=len({q['image'] for q in cases}))
        idx={t:i for i,t in enumerate(sorted({q['image'] for q in cases}))}
        ids=np.repeat([idx[q['image']] for q in cases],2)
        vectors={}
        for m in METHODS:
            overlaps=[];hit=[]
            for q in cases:
                for seed in (0,1):
                    key=f"{m}/{q['index']:02d}-{seed}"
                    conf,b=boxes[q['group']][key][q['category']]
                    hit.append(int(conf>=.5))
                    overlaps.append(iou(np.array(b)/1024,np.array(q['box'])) if conf>=.5 else 0.)
            x=vectors[m]=np.asarray(overlaps)
            result[m]=dict(detected=sum(hit),mean=round(float(x.mean()),6),over_half=int((x>=.5).sum()))
        for m,n in [('pigment','fixed'),('pigment','neutral'),('pigment','infill'),('relief','pigment'),('pigment','reference'),('relief','reference')]:
            result[m+'_minus_'+n]=interval(vectors[m]-vectors[n],ids)
    save('position',out);print(out['all'])
if __name__=='__main__':
    if '--report' not in sys.argv:truth()
    report()
