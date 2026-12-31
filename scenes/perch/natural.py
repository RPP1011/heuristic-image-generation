"""COCO multi-object slice. Select with caption words and annotations only."""
from pathlib import Path
import re,json,random,zipfile
from collections import defaultdict
def read(f):return json.loads(Path(f+'.json').read_text())
def main():
    old=read('exclude')
    used=set(old['image'])|{r.get('image') for r in read('holdout')}
    texts=set(old['text'])|{r['text'].lower() for r in read('holdout')}
    with zipfile.ZipFile('anno.zip') as z:
        texts.update(r['caption'].strip().lower() for r in json.load(z.open('annotations/captions_train2017.json'))['annotations'])
        ann=json.load(z.open('annotations/instances_val2017.json'))
        caps=json.load(z.open('annotations/captions_val2017.json'))['annotations']
    labels={r['id']:r['name'] for r in ann['categories']}
    names=defaultdict(set)
    for a in ann['annotations']:
        if not a['iscrowd']:names[a['image_id']].add(labels[a['category_id']])
    words={x:x for x in labels.values()}
    words.update({'sofa':'couch','table':'dining table','phone':'cell phone','bike':'bicycle','plane':'airplane'})
    rx=re.compile(r'\b('+'|'.join(sorted(words,key=len,reverse=True))+r')\b')
    rng=random.Random(67719)
    rng.shuffle(caps)
    rows=[]
    for r in caps:
        i=r['image_id']
        s=r['caption'].strip()
        if i in used or s.lower() in texts:continue
        matches=list(rx.finditer(s.lower()))
        if len(matches)!=2:continue
        a,b=matches
        if not re.search(r'\b(on|atop)\b',s[a.end():b.start()].lower()):continue
        x,y=words[a[0]],words[b[0]]
        if x==y or {x,y}-names[i]:continue
        rows.append(dict(index=len(rows),text=s,image=i,caption=r['id'],first=x,second=y,
                         relation='on',seeds=[rng.randrange(2**31) for _ in range(2)]))
        used.add(i)
        if len(rows)==48:break
    print(len(rows))
    assert len(rows)==48
    Path('natural.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main()
