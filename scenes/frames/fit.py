"""Build an inverted index of training keywords and box configurations, never image pixels."""
import json,math,hashlib,gzip,zipfile,re
from pathlib import Path
from collections import defaultdict,Counter

def main():
    names=json.loads(Path('../grounding/evidence.json').read_text())['names']
    with zipfile.ZipFile('anno.zip') as z:
        det=json.loads(z.read('annotations/instances_train2017.json'))
        labels={c['id']:names.index(c['name']) for c in det['categories']}
        sizes={p['id']:(p['width'],p['height']) for p in det['images']}
        boxes=defaultdict(list)
        for r in det['annotations']:
            if r['iscrowd']:continue
            i=r['image_id']
            w,h=sizes[i]
            x,y,a,b=r['bbox']
            if a*b<.003*w*h:continue
            box=[labels[r['category_id']],*[max(1,min(255,round(255*u))) for u in ((x+a/2)/w,(y+b/2)/h,a/w,b/h)]]
            boxes[i].append((a*b,box))
        del det
        docs=defaultdict(Counter)
        stop=set('a an the of this that is are some as with and in on at for by from into to out it its his her their there has have was be up very large small two one three several'.split())
        for c in json.loads(z.read('annotations/captions_train2017.json'))['annotations']:
            i=c['image_id']
            if i not in boxes:continue
            words=re.findall('[a-z0-9]+',c['caption'].lower())
            terms={x for x in words if len(x)>1 and x not in stop}
            terms.update(a+' '+b for a,b in zip(words,words[1:]) if a not in stop and b not in stop)
            docs[i].update(terms)
    df=Counter(t for d in docs.values() for t in d)
    vocab=sorted(t for t,n in df.items() if n>=24)
    ids={t:j for j,t in enumerate(vocab)}
    # One posting per image and term. Bin agreement across distinct captions.
    posts=[[] for t in vocab]
    frames=[]
    for i in sorted(docs):
        points=[b for _,b in sorted(boxes[i],reverse=True)[:7]]
        j=len(frames)
        frames.append([i,*[x for b in points for x in b]])
        for t,n in docs[i].items():
            if t in ids:posts[ids[t]].append(j*4+min(n-1,3))
    out=dict(names=names,terms=vocab,frames=frames,postings=posts)
    raw=gzip.compress(json.dumps(out,separators=(',',':')).encode(),compresslevel=6,mtime=0)
    dest=Path('checkpoint');dest.mkdir(exist_ok=True)
    for p in dest.glob('f*.chunk'):p.unlink()
    for j,i in enumerate(range(0,len(raw),490000)):
        (dest/f'f{j:02d}.chunk').write_bytes(raw[i:i+490000])
    print(len(frames),'scenes',len(vocab),'terms',sum(map(len,posts)),'postings')
    print(len(raw),hashlib.sha256(raw).hexdigest())
if __name__=='__main__':main()
