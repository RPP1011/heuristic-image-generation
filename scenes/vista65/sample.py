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
    for p in json.loads(Path('../motif/holdout.json').read_text())+json.loads(Path('../motif/confirm/holdout.json').read_text())+json.loads(Path('../splice55/holdout.json').read_text())+json.loads(Path('../stencil/holdout.json').read_text())+json.loads(Path('../stencil/natural.json').read_text())+json.loads(Path('../stencil/focus.json').read_text())+json.loads(Path('../pivot57/holdout.json').read_text())+json.loads(Path('../pivot57/natural.json').read_text())+sum((json.loads(Path('../graft58/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum((json.loads(Path('../contrast59/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum([json.loads(Path('../'+f+'.json').read_text()) for f in ('stream62/holdout','stream62/focus','scope63/contrast','scope63/confirm','gesture64/holdout','gesture64/natural')],[]):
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
    rng=random.Random(65047221)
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
    # Separate scene test. Condition on actual foreground-independent category
    # labels in validation and an explicit mention. Sample equally across concepts.
    with zipfile.ZipFile('pan.zip') as z:
        ann=json.load(z.open('annotations/panoptic_val2017.json'))
    area={q['id']:q['width']*q['height'] for q in ann['images']}
    labels={r['image_id']:{q['category_id'] for q in r['segments_info'] if q['area']>=.075*area[r['image_id']]} for r in ann['annotations']}
    classes={q['id']:q['name'].split('-')[0] for q in ann['categories'] if not q['isthing']}
    choices=defaultdict(list)
    for r in valid:
        i=r['image_id'];t=r['caption'].strip()
        if i in seen or t.lower() in used:continue
        for cat in sorted(labels.get(i,set())&classes.keys()):
            if re.search(r'\b'+classes[cat]+r'(?:s|es)?\b',t,re.I):choices[cat].append(r)
    examples=[]
    while len(examples)<48:
        before=len(examples)
        for cat in sorted(choices):
            while choices[cat]:
                r=choices[cat].pop()
                i=r['image_id'];t=r['caption'].strip()
                if i in seen or t.lower() in used or not allowed(t):continue
                seen.add(i);used.add(t.lower());similar.append(signature(t))
                examples.append(dict(index=len(examples),text=t,image=i,caption=r['id'],category=cat,word=classes[cat],seeds=[rng.randrange(2**31) for _ in range(2)]))
                break
            if len(examples)==48:break
        assert len(examples)>before
    Path('natural.json').write_text(json.dumps(examples,indent=1)+'\n')
    return items

if __name__=='__main__':
    result=json.dumps(sample(),indent=1)+'\n'
    f=Path('holdout.json')
    if f.exists():assert f.read_text()==result
    f.write_text(result)
    print('DONE',hashlib.sha256(result.encode()).hexdigest())
