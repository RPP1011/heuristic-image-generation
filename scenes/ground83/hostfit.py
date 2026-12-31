"""Estimate support geometry for differently sized, co-visible training instances."""
from collections import defaultdict,Counter
import numpy as np
from align import get,save
def train():
    ann=get('anno.zip','annotations/instances_train2017.json','113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268')
    labels={r['id']:r['name'] for r in ann['categories']}
    scenes=defaultdict(list)
    freq=Counter()
    for q in ann['annotations']:
        if q['iscrowd'] or q['area']<600:continue
        k=labels[q['category_id']]
        x,y,w,h=q['bbox'];freq[k]+=1
        scenes[q['image_id']].append((k,x,y,w,h))
    rows=defaultdict(list)
    for scene in scenes.values():
        for host,x,y,w,h in scene:
            if min(w,h)<50:continue
            for guest,a,b,c,d in scene:
                if guest==host or max(c,d)>.93*max(w,h) or guest=='person':continue
                cover=max(0,min(a+c,x+w)-max(x,a))*max(0,min(b+d,y+h)-max(y,b))/(c*d)
                if cover<.55:continue
                v=[(a+c/2-x)/w,(b+d/2-y)/h,max(c,d)/max(w,h)]
                rows[host].append(v);rows[host+'|'+guest].append(v)
    out={k:dict(n=len(v),mean=np.median(v,axis=0).round(4).tolist(),
        rate=round(len(v)/freq[k.split('|')[0]],5)) for k,v in rows.items() if len(v)>=12}
    save('hosts',out)
    print(sorted([(v['rate'],k,v['mean']) for k,v in out.items() if '|' not in k],reverse=True)[:18])
if __name__=='__main__':train()
