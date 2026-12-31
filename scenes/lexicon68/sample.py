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
    for p in json.loads(Path('../motif/holdout.json').read_text())+json.loads(Path('../motif/confirm/holdout.json').read_text())+json.loads(Path('../splice55/holdout.json').read_text())+json.loads(Path('../stencil/holdout.json').read_text())+json.loads(Path('../stencil/natural.json').read_text())+json.loads(Path('../stencil/focus.json').read_text())+json.loads(Path('../pivot57/holdout.json').read_text())+json.loads(Path('../pivot57/natural.json').read_text())+sum((json.loads(Path('../graft58/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum((json.loads(Path('../contrast59/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum([json.loads(Path('../'+f+'.json').read_text()) for f in ('stream62/holdout','stream62/focus','scope63/contrast','scope63/confirm','gesture64/holdout','gesture64/natural','vista65/holdout','vista65/natural','constellation66/holdout','constellation66/natural','constellation66/focus','contour67/holdout','contour67/natural')],[]):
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
    rng=random.Random(6808597)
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
    # Diagnostic sample with two distinct, unambiguous named COCO classes.
    with zipfile.ZipFile('anno.zip') as z:
        ann=json.load(z.open('annotations/instances_val2017.json'))
    classes={q['id']:q['name'] for q in ann['categories']}
    extra={'person':'man woman child boy girl player surfer skier rider adult lady guy',
           'sports ball':'ball','dining table':'table','airplane':'plane','couch':'sofa',
           'refrigerator':'fridge','tv':'television','donut':'doughnut','bicycle':'bike',
           'motorcycle':'motorbike','cell phone':'phone','tennis racket':'racket racquet'}
    area={q['id']:q['width']*q['height'] for q in ann['images']}
    labels=defaultdict(lambda:defaultdict(list))
    for r in ann['annotations']:
        i=r['image_id']
        if not r['iscrowd'] and r['area']/area[i]>.003:
            labels[i][classes[r['category_id']]].append(r['bbox'])
    examples=[]
    for person in (False,True):
        count=0;repeats=defaultdict(int)
        for r in valid:
            i=r['image_id'];t=r['caption'].strip()
            if i in seen or t.lower() in used:continue
            names=[]
            for c,boxes in labels[i].items():
                if len(boxes)!=1:continue
                hits=[m.start() for w in [c]+extra.get(c,'').split() if (m:=re.search(r'\b'+w+r'\b',t,re.I))]
                if hits:names.append((min(hits),c))
            if len(names)<2 or ('person' in [v for _,v in names])!=person:continue
            names=[v for _,v in sorted(names,key=lambda k:(k[1]!='person',k[0]))[:2]]
            pair=tuple(sorted(names))
            if repeats[pair]>=3 or not allowed(t):continue
            seen.add(i);used.add(t.lower());similar.append(signature(t));repeats[pair]+=1
            examples.append(dict(index=len(examples),text=t,image=i,caption=r['id'],pair=names,
                boxes=[labels[i][c][0] for c in names],seeds=[rng.randrange(2**31) for _ in range(2)]))
            count+=1
            if count==24:break
        assert count==24
    assert len(examples)==48
    Path('natural.json').write_text(json.dumps(examples,indent=1)+'\n')
    # Secondary stress test. One prominent labeled object is named explicitly by
    # other captions but absent from this prompt's literal COCO vocabulary.
    from motif import ALIASES
    def literal(t):
        return {c for c in classes.values() if any(re.search(r'\b'+re.escape(w)+r'(?:s|es)?\b',t,re.I)
                       for w in [c]+ALIASES.get(c,'').split())}
    others=defaultdict(list)
    for r in valid:others[r['image_id']].append(r['caption'])
    focus=[];limit=defaultdict(int)
    for r in valid:
        i=r['image_id'];t=r['caption'].strip()
        if i in seen or t.lower() in used or not 8<=len(t)<=190 or literal(t) or not allowed(t):continue
        candidates=[]
        for c,boxes in labels[i].items():
            if limit[c]>=5:continue
            frac=max(b[2]*b[3] for b in boxes)/area[i]
            if frac<.05:continue
            n=sum(c in literal(s) for s in others[i])
            if n>=2:candidates.append((n,frac,c))
        if not candidates:continue
        n,frac,c=max(candidates)
        seen.add(i);limit[c]+=1;used.add(t.lower());similar.append(signature(t))
        focus.append(dict(index=len(focus),text=t,image=i,caption=r['id'],pair=[c],
                     mentions=n,seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(focus)==48:break
    assert len(focus)==48,len(focus)
    Path('focus.json').write_text(json.dumps(focus,indent=1)+'\n')
    return items

if __name__=='__main__':
    result=json.dumps(sample(),indent=1)+'\n'
    f=Path('holdout.json')
    if f.exists():assert f.read_text()==result
    f.write_text(result)
    print('DONE',hashlib.sha256(result.encode()).hexdigest())
