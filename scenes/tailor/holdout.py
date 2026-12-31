"""Sample previously unused PartiPrompts rows and COCO validation captions with fixed seeds."""
from pathlib import Path
import random,json,csv,hashlib,zipfile,urllib.request
from collections import defaultdict

def sample():
    skip=json.loads(Path('exclude.json').read_text())
    used=set(skip['text'])
    raw=Path('parti.tsv')
    if not raw.exists():
        urllib.request.urlretrieve('https://raw.githubusercontent.com/google-research/parti/main/PartiPrompts.tsv',raw)
    assert hashlib.sha256(raw.read_bytes()).hexdigest()=='fab29e41bb512a169b56acab4cf2a41dcb675e285df2efcde6640c7dd3c440eb'
    rng=random.Random(23917541)
    items=[]
    def add(text,group,**ids):
        used.add(text.lower())
        items.append(dict(index=len(items),text=text,group=group,seeds=[rng.randrange(2**31) for j in range(2)],**ids))
    rows=defaultdict(list)
    for i,r in enumerate(csv.DictReader(raw.open(),delimiter='\t',quoting=csv.QUOTE_NONE)):
        t=r['Prompt'].strip()
        if i not in skip['row'] and t.lower() not in used and 0<len(t)<=350:
            rows[r['Category']].append((i,t))
    # Up to four per category. Backfill from all remaining rows if a category runs out.
    pool=[]
    for category in sorted(rows):
        a=rows[category]
        rng.shuffle(a)
        count=0
        for i,t in a:
            if t.lower() in used:continue
            if count<4:
                add(t,'parti',row=i,category=category)
                count+=1
            else:pool.append((i,t,category))
    rng.shuffle(pool)
    for i,t,category in pool:
        if len(items)==48:break
        if t.lower() not in used:add(t,'parti',row=i,category=category)
    assert len(items)==48
    seen=set(skip['image'])
    with zipfile.ZipFile('anno.zip') as z:
        used.update(r['caption'].strip().lower() for r in json.load(z.open('annotations/captions_train2017.json'))['annotations'])
        a=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda r:r['id'])
    rng.shuffle(a)
    for r in a:
        i=r['image_id'];t=r['caption'].strip()
        if i in seen or t.lower() in used or not 0<len(t)<=350:continue
        seen.add(i)
        add(t,'coco',image=i,caption=r['id'])
        if len(items)==96:break
    assert len(items)==96
    return items

if __name__=='__main__':
    result=json.dumps(sample(),indent=1)+'\n'
    f=Path('holdout.json')
    if f.exists():assert f.read_text()==result
    f.write_text(result)
    print('DONE',hashlib.sha256(result.encode()).hexdigest())
