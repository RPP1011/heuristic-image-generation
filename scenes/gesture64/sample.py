"""Sample previously unused PartiPrompts rows and COCO validation captions with fixed seeds."""
from pathlib import Path
import re,random,json,csv,hashlib,zipfile,urllib.request
from collections import defaultdict

def sample():
    skip=json.loads(Path('../motif/exclude.json').read_text())
    used=set(skip['text'])
    raw=Path('parti.tsv')
    if not raw.exists():
        urllib.request.urlretrieve('https://raw.githubusercontent.com/google-research/parti/main/PartiPrompts.tsv',raw)
    assert hashlib.sha256(raw.read_bytes()).hexdigest()=='fab29e41bb512a169b56acab4cf2a41dcb675e285df2efcde6640c7dd3c440eb'
    for p in json.loads(Path('../motif/holdout.json').read_text())+json.loads(Path('../motif/confirm/holdout.json').read_text())+json.loads(Path('../splice55/holdout.json').read_text())+json.loads(Path('../stencil/holdout.json').read_text())+json.loads(Path('../stencil/natural.json').read_text())+json.loads(Path('../stencil/focus.json').read_text())+json.loads(Path('../pivot57/holdout.json').read_text())+json.loads(Path('../pivot57/natural.json').read_text())+sum((json.loads(Path('../graft58/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum((json.loads(Path('../contrast59/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum([json.loads(Path('../'+f+'.json').read_text()) for f in ('stream62/holdout','stream62/focus','scope63/contrast','scope63/confirm')],[]):
        used.add(p['text'].lower())
        if 'image' in p:skip['image'].append(p['image'])
        if 'row' in p:skip['row'].append(p['row'])
    signature=lambda t:set(re.findall('[a-z0-9]+',t.lower()))
    def allowed(t):
        if re.search(r'\b(naked|nudity|nude|topless|lingerie|sexual|porn|unclothed|nudes|bikini|bare|shirtless|sex|underwear|breasts?|undressed|bathing|swimsuit|erotic|stripper|boudoir|diapers?|bath|bathtub)\b',t,re.I):return False
        a=signature(t)
        return all(len(a&b)<.8*max(1,len(a|b)) for b in similar if len(b)>=.8*len(a) and len(a)>=.8*len(b))
    similar=[signature(t) for t in sorted(used)]
    with zipfile.ZipFile('anno.zip') as z:
        train={r['caption'].strip().lower() for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
        used.update(train)
        valid=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda r:r['id'])
    rng=random.Random(9931702)
    items=[]
    def add(text,group,**ids):
        used.add(text.lower());similar.append(signature(text))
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
            if t.lower() in used or not allowed(t):continue
            if count<4:
                add(t,'parti',row=i,category=category)
                count+=1
            else:pool.append((i,t,category))
    rng.shuffle(pool)
    for i,t,category in pool:
        if len(items)==48:break
        if t.lower() not in used and allowed(t):add(t,'parti',row=i,category=category)
    assert len(items)==48
    seen=set(skip['image'])
    rng.shuffle(valid)
    for r in valid:
        i=r['image_id'];t=r['caption'].strip()
        if i in seen or t.lower() in used or not 0<len(t)<=350 or not allowed(t):continue
        seen.add(i)
        add(t,'coco',image=i,caption=r['id'])
        if len(items)==96:break
    assert len(items)==96
    assert not any(t['group']=='parti' and t['text'].lower() in train for t in items)
    with zipfile.ZipFile('anno.zip') as z:
        ann=json.load(z.open('annotations/instances_val2017.json'))
    cats={a['id']:a['name'] for a in ann['categories']}
    labels=defaultdict(set)
    for r in ann['annotations']:
        if not r['iscrowd']:labels[r['image_id']].add(cats[r['category_id']])
    aliases={'bicycle':['bike'],'motorcycle':['motorbike'],'sports ball':['ball'],'cell phone':['phone'],'tennis racket':['racket','racquet']}
    examples=[]
    for r in valid:
        i=r['image_id'];t=r['caption'].strip()
        if i in seen or t.lower() in used or 'person' not in labels[i] or not allowed(t):continue
        if not re.search(r'\b(man|woman|person|boy|girl|rider|player|guy|lady|skater|skier|child|surfer|gentleman|batter|snowboarder)\b',t,re.I):continue
        if not re.search(r'\b(?:rid\w+|hold\w+|carr\w+|sitt\w+|stand\w+|hit\w+|throw\w+|ski\w*|skat\w+|snowboard\w*|surfi\w+|swing\w+|using|talk\w+|eat\w+|play\w+|catch\w+|jump\w+)\b',t,re.I):continue
        props=[n for n in sorted(labels[i]-{'person'}) if any(re.search(r'\b'+w+r'(?:es|s)?\b',t,re.I) for w in [n]+aliases.get(n,[]))]
        if not props:continue
        seen.add(i);used.add(t.lower());similar.append(signature(t))
        examples.append(dict(index=len(examples),text=t,image=i,caption=r['id'],props=props,seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(examples)==48:break
    assert len(examples)==48
    Path('natural.json').write_text(json.dumps(examples,indent=1)+'\n')
    return items

if __name__=='__main__':
    result=json.dumps(sample(),indent=1)+'\n'
    f=Path('holdout.json')
    if f.exists():assert f.read_text()==result
    f.write_text(result)
    print('DONE',hashlib.sha256(result.encode()).hexdigest())
