"""Fit caption evidence for contact, with image-level exclusion by object class."""
import json,zipfile,hashlib,re
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from landmarks import actors,measure,words,find
ROLES=['hand','foot','seat','apart']
def features(t,kind):
    for w in words(kind):t=re.sub(r'\b'+w+r'\b',' object ',t.lower())
    v=re.findall('[a-z]+',t)
    return sorted((set(v)|{a+' '+b for a,b in zip(v,v[1:])})-{'the','a','an','of','is','object'})
def main():
    assert hashlib.sha256(Path('anno.zip').read_bytes()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
    with zipfile.ZipFile('anno.zip') as z:
        human=actors(json.load(z.open('annotations/person_keypoints_train2017.json')))
        captions=defaultdict(list)
        for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if r['image_id'] in human:captions[r['image_id']].append(r['caption'].lower())
        ann=json.load(z.open('annotations/instances_train2017.json'))
    cats={r['id']:r['name'] for r in ann['categories']}
    objs=defaultdict(lambda:defaultdict(list))
    for r in ann['annotations']:
        if r['image_id'] in human:objs[r['image_id']][cats[r['category_id']]].append(r)
    del ann
    counts=defaultdict(Counter)
    by=defaultdict(lambda:defaultdict(Counter))
    stats=defaultdict(list)
    used=set()
    for i,labels in objs.items():
        if len(human[i])!=1:continue
        for name,items in labels.items():
            if name=='person' or len(items)!=1:continue
            texts=[t for t in captions[i] if find(t,name)>=0]
            if not texts:continue
            d=measure(human[i][0],items[0])
            if not d:continue
            used.add(i)
            role=d['role']
            stats[name].append((role,[d['x'],d['y'],d['ratio']],sorted(labels)))
            for t in texts:
                for k in ['*']+features(t,name):
                    counts[k][role]+=1
                    for c in labels:
                        if c!='person':by[c][k][role]+=1
    def pack(c):return [c[a] for a in ROLES]
    def median(rows):
        return {label:[len(r),*np.median(r,axis=0).round(4).tolist()] for label in ROLES
                if (r:=[v for l,v,_ in rows if l==label])}
    keep={k:pack(v) for k,v in counts.items() if sum(v.values())>=12}
    removal={k:{t:pack(w) for t,w in v.items() if t in keep} for k,v in by.items()}
    records=sum(stats.values(),[])
    geometry={k:median([row for row in records if k not in row[2]]) for k in sorted(by)}
    geometry['*']=median(records)
    for k,v in by.items():
        assert sum(v['*'].values())>=len(stats.get(k,[]))
    meta=dict(images=len(used),pairs=len(records),tokens=len(keep),captions=sum(keep['*']),roles=keep['*'])
    data=dict(stats=meta,all=keep,subtract=removal,pooled=geometry,named={k:median(v) for k,v in stats.items()})
    Path('rules.json').write_text(json.dumps(data,separators=(',',':'),sort_keys=True)+'\n')
    print(meta)
if __name__=='__main__':main()
