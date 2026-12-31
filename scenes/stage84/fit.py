"""Group the training captions by image and attach visible COCO labels."""
import numpy as np,re,json,hashlib,zipfile
from collections import Counter,defaultdict
from pathlib import Path
STOP=set('a the in of on an with and to is there are for by at very some this that it has its two one three several next other their his her as about be have from into many bunch large small little all or another something what picture image photo showing seen standing sitting front side close beside'.split())
def tokens(text):
    return {w for w in re.findall('[a-z]+',text.lower()) if w not in STOP and len(w)>1}
def build():
    assert hashlib.sha256(Path('anno.zip').read_bytes()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
    with zipfile.ZipFile('anno.zip') as z:
        def train(t):return json.load(z.open('annotations/'+t+'_train2017.json'))
        ann=train('instances')
        area={i['id']:i['width']*i['height'] for i in ann['images']}
        ids=sorted(area);lut={i:j for j,i in enumerate(ids)}
        labels={i['id']:i['name'] for i in ann['categories']}
        objects=np.zeros((len(ids),max(labels)+1),dtype='uint8')
        for r in ann['annotations']:
            if r['iscrowd']:continue
            i=r['image_id'];k=lut[i];c=r['category_id']
            a=r['area']/area[i]
            if a>=.001:objects[k,c]=max(objects[k,c],round(255*np.sqrt(min(1.,a))))
        del ann
        words=[Counter() for _ in ids]
        df=Counter()
        for r in train('captions')['annotations']:
            words[lut[r['image_id']]].update(tokens(r['caption']))
        for row in words:df.update(row.keys())
        vocab=sorted(w for w,c in df.items() if c>=8)
        idx={w:i for i,w in enumerate(vocab)}
    assert len(idx)<65535
    ptr=[0];post=[];freq=[]
    for row in words:
        for w,n in sorted(row.items()):
            if w in idx:post.append(idx[w]);freq.append(n)
        ptr.append(len(post))
    np.savez_compressed('corpus.npz',ids=np.array(ids,'i'),labels=json.dumps(labels),objects=objects,
        vocab=np.array(vocab),ptr=np.array(ptr,'i'),post=np.array(post,'uint16'),freq=np.array(freq,'uint8'))
    info=dict(scenes=len(ids),class_links=int(np.count_nonzero(objects)),classes=len(labels),words=len(vocab),postings=len(post),
              bytes=Path('corpus.npz').stat().st_size,sha256=hashlib.sha256(Path('corpus.npz').read_bytes()).hexdigest())
    Path('fit.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,'FITTED')
if __name__=='__main__':build()
