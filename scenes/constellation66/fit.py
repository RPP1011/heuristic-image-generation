"""Compile COCO training instances into compact, caption-indexed object ensembles."""
from collections import Counter,defaultdict
import re,zipfile,json,math
from pathlib import Path
from plan import tokens

def build():
    with zipfile.ZipFile('anno.zip') as z:
        a=json.load(z.open('annotations/instances_train2017.json'))
        classes={c['id']:c['name'] for c in a['categories']}
        sides={r['id']:max(r['height'],r['width']) for r in a['images']}
        boxes=defaultdict(list)
        for q in a['annotations']:
            i=q['image_id'];s=sides[i]
            if q['iscrowd'] or q['area']<.001*s*s:continue
            x,y,w,h=q['bbox']
            if min(w,h)<6:continue
            boxes[i].append([q['category_id'],*[round(512*v/s) for v in (x+w/2,y+h/2,w,h)]])
        del a
        docs=defaultdict(Counter)
        for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if len(boxes[r['image_id']])>=2:
                docs[r['image_id']].update(sorted(set(tokens(r['caption']))))
    freq=Counter(t for doc in docs.values() for t in doc)
    vocab={t:round(math.log((len(docs)+1)/(v+1)),3) for t,v in sorted(freq.items()) if v>=25}
    codes={t:i for i,t in enumerate(vocab)}
    rows=[]
    for i,d in sorted(docs.items()):
        # Prioritize large visible instances. Keep repeats as distinct slots.
        b=sorted(boxes[i],key=lambda r:-r[3]*r[4])[:12]
        words=sorted((t for t in d if t in vocab),key=lambda w:(-vocab[w]*math.sqrt(d[w]),w))[:16]
        rows.append([i,b,sorted(codes[t] for t in words)])
    with zipfile.ZipFile('layouts.zip','w') as z:
        z.writestr(zipfile.ZipInfo('layout.json'),json.dumps(dict(names=classes,
             vocab=list(vocab.items()),rows=rows),separators=(',',':')),compress_type=zipfile.ZIP_DEFLATED)
    print('TRAINED',len(rows),sum(len(r[1]) for r in rows),len(vocab))

if __name__=='__main__':build()
