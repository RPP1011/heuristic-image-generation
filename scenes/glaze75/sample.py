"""Sample previously unused DrawBench, COCO validation and T2I-CompBench prompts with fixed seeds."""
from pathlib import Path
import re,random,json,csv,hashlib,zipfile,urllib.request
from collections import defaultdict

def sample():
    skip=json.loads(Path('../motif/exclude.json').read_text())
    used=set(skip['text'])
    raw=Path('draw.csv')
    assert hashlib.sha256(raw.read_bytes()).hexdigest()=='5f50241927354d1879b5b0b27cd3c83e8e6816a19fcc9c559053e8d09781c392'
    for p in json.loads(Path('../motif/holdout.json').read_text())+json.loads(Path('../motif/confirm/holdout.json').read_text())+json.loads(Path('../splice55/holdout.json').read_text())+json.loads(Path('../stencil/holdout.json').read_text())+json.loads(Path('../stencil/natural.json').read_text())+json.loads(Path('../stencil/focus.json').read_text())+json.loads(Path('../pivot57/holdout.json').read_text())+json.loads(Path('../pivot57/natural.json').read_text())+sum((json.loads(Path('../graft58/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum((json.loads(Path('../contrast59/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum([json.loads(Path('../'+f+'.json').read_text()) for f in ('stream62/holdout','stream62/focus','scope63/contrast','scope63/confirm','gesture64/holdout','gesture64/natural','vista65/holdout','vista65/natural','constellation66/holdout','constellation66/natural','constellation66/focus','contour67/holdout','contour67/natural','lexicon68/holdout','lexicon68/natural','lexicon68/focus','attach69/holdout','attach69/natural','attach69/focus','marks70/holdout','marks70/natural','alloy71/holdout','alloy71/natural','tessera72/holdout','tessera72/natural','grip73/holdout','grip73/natural','fresco74/holdout','fresco74/natural')],[]):
        used.add(p['text'].lower())
        if 'image' in p:skip['image'].append(p['image'])
        if 'row' in p:skip['row'].append(p['row'])
    signature=lambda t:set(re.findall('[a-z0-9]+',t.lower()))
    def allowed(t):
        if re.search(r'\b(naked|nudity|nude|topless|lingerie|sexual|porn|unclothed|nudes|bikini|bare|shirtless|bathing suit|nakedness|swimwear|bikinis|no shirt|without a shirt|sex|underwear|breasts?|undressed|bathing|swimsuit|erotic\w*|bondage|stripper|boudoir|diapers?|bath|bathtub)\b',t,re.I):return False
        a=signature(t)
        return all(len(a&b)<.8*max(1,len(a|b)) for b in similar if len(b)>=.8*len(a) and len(a)>=.8*len(b))
    similar=[signature(t) for t in sorted(used)]
    with zipfile.ZipFile('anno.zip') as z:
        train={r['caption'].strip().lower() for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
        used.update(train)
        valid=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda r:r['id'])
    rng=random.Random(7519433)
    items=[]
    def add(text,group,**ids):
        used.add(text.lower());similar.append(signature(text))
        items.append(dict(index=len(items),text=text,group=group,seeds=[rng.randrange(2**31) for j in range(2)],**ids))
    pool=list(enumerate(csv.DictReader(raw.open(encoding='utf-8-sig'))))
    rng.shuffle(pool)
    for i,r in pool:
        t=r['Prompts'].strip()
        if t.lower() not in used and allowed(t):add(t,'drawbench',drawbench=i,category=r['Category'])
        if len(items)==48:break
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
    assert not any(t['group']=='drawbench' and t['text'].lower() in train for t in items)
    # Select two distinct color mentions without consulting the generator vocabulary.
    colors=re.compile(r'\b(red|blue|green|yellow|orange|purple|pink|black|white|brown|gray|grey)\b',re.I)
    pool=list(enumerate(Path('color.txt').read_text().splitlines()))
    rng.shuffle(pool)
    lines={t.strip():i for i,t in pool}
    examples=[]
    for i,line in pool:
        t=line.strip()
        hits=list(colors.finditer(t))
        if len(hits)!=2:continue
        a,b=hits
        if a.group().lower()==b.group().lower() or t.lower() in used or not allowed(t):continue
        swapped=t[:a.start()]+b.group()+t[a.end():b.start()]+a.group()+t[b.end():]
        if swapped.lower() in used or swapped not in lines:continue
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for cap in (t,swapped):
            used.add(cap.lower());similar.append(signature(cap))
            examples.append(dict(index=len(examples),text=cap,group='color',color_row=lines[cap],seeds=seeds))
        if len(examples)==96:break
    print('pairs',len(examples)//2)
    assert len(examples)==96
    Path('natural.json').write_text(json.dumps(examples,indent=1)+'\n')
    return items

if __name__=='__main__':
    result=json.dumps(sample(),indent=1)+'\n'
    f=Path('holdout.json')
    if f.exists():assert f.read_text()==result
    f.write_text(result)
    print('DONE',hashlib.sha256(result.encode()).hexdigest())
