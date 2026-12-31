"""Compile full COCO train scenes with caption postings. No image pixels or validation rows."""
import numpy as np, re, json, hashlib, zipfile
from collections import Counter,defaultdict
from pathlib import Path
STOP=set('a the in of on an with and to is there are for by at very some this that it has its two one three several next other their his her as about be have from into'.split())
def tokens(text):
    return {w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith('ss') else w
            for w in re.findall('[a-z]+',text.lower()) if w not in STOP and len(w)>1}

def build():
    assert hashlib.sha256(Path('anno.zip').read_bytes()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
    with zipfile.ZipFile('anno.zip') as z:
        def train(t):return json.load(z.open('annotations/'+t+'_train2017.json'))
        ann=train('instances')
        sizes={i['id']:(i['width'],i['height']) for i in ann['images']}
        classes={i['id']:i['name'] for i in ann['categories']}
        boxes=defaultdict(list)
        for r in ann['annotations']:
            i=r['image_id'];W,H=sizes[i]
            x,y,w,h=r['bbox']
            if r['iscrowd'] or r['area']<.0015*W*H or min(w,h)<3:continue
            d=max(W,H)
            boxes[i].append((w*h,r['category_id'],.5+(x+w/2-W/2)/d,.5+(y+h/2-H/2)/d,max(w,h)/d,w/d,h/d))
        del ann
        ids=sorted(i for i in boxes if len(boxes[i])>=2)
        lut={i:j for j,i in enumerate(ids)}
        words=defaultdict(Counter)
        for q in train('captions')['annotations']:
            k=lut.get(q['image_id'])
            if k is None:continue
            for word in tokens(q['caption']):words[word][k]+=1
    words={w:c for w,c in sorted(words.items()) if len(c)>=18}
    # Slots sorted by area. XY and size use the same unit for rectangular photos.
    a=np.zeros((len(ids),10,6),'uint8')
    for k,i in enumerate(ids):
        for j,(_,c,*xy) in enumerate(sorted(boxes[i],reverse=True)[:10]):
            a[k,j]=[c]+[max(1,min(255,round(v*255))) for v in xy]
    ptr=[0];post=[];freq=[]
    for c in words.values():
        for k,n in sorted(c.items()):post.append(k);freq.append(n)
        ptr.append(len(post))
    np.savez_compressed('scenes.npz',id=np.array(ids,'i'),slots=a,labels=json.dumps(classes),vocab=np.array(list(words)),
        ptr=np.array(ptr,'i'),post=np.array(post,'i'),freq=np.array(freq,'uint8'))
    info=dict(scenes=len(ids),objects=int(np.count_nonzero(a[:,:,0])),classes=len(classes),words=len(words),postings=len(post),
              bytes=Path('scenes.npz').stat().st_size,sha256=hashlib.sha256(Path('scenes.npz').read_bytes()).hexdigest())
    Path('fit.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,'FITTED')
if __name__=='__main__':build()
