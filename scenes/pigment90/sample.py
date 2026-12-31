"""Sample previously unused Flickr8k and COCO validation plus additional T2I-CompBench prompts with fixed seeds."""
from pathlib import Path
import re,random,json,csv,hashlib,zipfile,urllib.request
from collections import defaultdict

def sample(confirm=False):
    skip=json.loads(Path('../motif/exclude.json').read_text())
    used=set(skip['text'])
    for p in json.loads(Path('../motif/holdout.json').read_text())+json.loads(Path('../motif/confirm/holdout.json').read_text())+json.loads(Path('../splice55/holdout.json').read_text())+json.loads(Path('../stencil/holdout.json').read_text())+json.loads(Path('../stencil/natural.json').read_text())+json.loads(Path('../stencil/focus.json').read_text())+json.loads(Path('../pivot57/holdout.json').read_text())+json.loads(Path('../pivot57/natural.json').read_text())+sum((json.loads(Path('../graft58/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum((json.loads(Path('../contrast59/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum([json.loads(Path('../'+f+'.json').read_text()) for f in ('stream62/holdout','stream62/focus','scope63/contrast','scope63/confirm','gesture64/holdout','gesture64/natural','vista65/holdout','vista65/natural','constellation66/holdout','constellation66/natural','constellation66/focus','contour67/holdout','contour67/natural','lexicon68/holdout','lexicon68/natural','lexicon68/focus','attach69/holdout','attach69/natural','attach69/focus','marks70/holdout','marks70/natural','alloy71/holdout','alloy71/natural','tessera72/holdout','tessera72/natural','grip73/holdout','grip73/natural','fresco74/holdout','fresco74/natural','glaze75/holdout','glaze75/natural','glaze75/extra','inlay76/holdout','inlay76/natural','inlay76/confirm','weave77/holdout','weave77/natural','tableau78/holdout','tableau78/natural','context79/holdout','context79/natural','figure80/holdout','figure80/natural','enact81/holdout','enact81/natural','enact81/focus','consensus82/holdout','consensus82/natural','consensus82/focus','ground83/holdout','ground83/natural','ground83/focus','stage84/holdout','stage84/natural','stage84/focus','folio85/holdout','folio85/natural','folio85/focus','relay86/holdout','relay86/natural','relay86/focus','cutwork87/holdout','cutwork87/natural','cutwork87/focus','cutwork87/confirm','infill88/holdout','infill88/natural','infill88/focus','infill88/confirm','atlas89/holdout','atlas89/natural','atlas89/focus','atlas89/confirm')],[]):
        used.add(p['text'].lower())
        if 'image' in p:skip['image'].append(p['image'])
        if 'row' in p:skip['row'].append(p['row'])
    for p in json.loads(Path('../atlas89/binding_rows.json').read_text())['prompts']:
        used.add(p['text'].lower())
    local=[]
    if confirm:
        local=sum([json.loads(Path(f+'.json').read_text()) for f in ['holdout','natural','focus']],[])
        for r in local:
            used.add(r['text'].lower())
            if 'image' in r:skip['image'].append(r['image'])
    signature=lambda t:set(re.findall('[a-z0-9]+',t.lower()))
    def allowed(t):
        if re.search(r'\b(cock|swimming|swimming trunks|trunks|naked|nudity|nude|topless|lingerie|sexual|porn|unclothed|nudes|bikini|bare|shirtless|bathing suit|nakedness|swimwear|bikinis|no shirt|without a shirt|sex|underwear|breasts?|undressed|bathing|swimsuit|erotic\w*|bondage|stripper|boudoir|diapers?|bath|bathtub|potty|bed sheets|swim shorts|swimmers|cigarettes|getting out of the water|massage|tattoo|seashore|baby|people in water|river washing|wakeboarder|boys? (?:on|lying on) a surfboard|wake-board|surfing in the ocean)\b',t,re.I):return False
        a=signature(t)
        return all(len(a&b)<.8*max(1,len(a|b)) for b in similar if len(b)>=.8*len(a) and len(a)>=.8*len(b))
    similar=[signature(t) for t in sorted(used)]
    with zipfile.ZipFile('anno.zip') as z:
        train={r['caption'].strip().lower() for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
        used.update(train)
        valid=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda r:r['id'])
    rng=random.Random(903401 if confirm else 9024863)
    n=12 if confirm else 24
    items=[]
    def add(text,group,**ids):
        used.add(text.lower());similar.append(signature(text))
        items.append(dict(index=len(items),text=text,group=group,seeds=[rng.randrange(2**31) for j in range(2)],**ids))
    if confirm:
        names='bicycle airplane train truck boat bird cat dog horse sheep cow elephant zebra giraffe backpack umbrella handbag suitcase bottle cup bowl banana apple sandwich chair couch bed clock vase teddy_bear car bus motorcycle stop_sign'.replace('_','-').split()
        colors='red green yellow blue purple'.split()
        combos=[(a,b) for a in names for b in names if a!=b]
        rng.shuffle(combos)
        for a,b in combos:
            a=a.replace('-',' ');b=b.replace('-',' ')
            left,right,edit=rng.sample(colors,3)
            variants=[(left,right),(edit,right),(right,left)]
            captions=[f'A {x} {a} beside a {y} {b}.' for x,y in variants]
            if any(t.lower() in used or not allowed(t) for t in captions):continue
            first=len(items)
            for j,(t,(x,y)) in enumerate(zip(captions,variants)):
                add(t,'controlled',pair=[a,b],colors=[x,y],variant=j,pair_id=first//3)
                items[-1]['seeds']=items[first]['seeds']
            if len(items)==72:break
        assert len(items)==72
        return items
    with zipfile.ZipFile('flickr.zip') as z:
        test=set(z.read('Flickr_8k.testImages.txt').decode().splitlines())
        pool=[v.split('\t') for v in z.read('Flickr8k.token.txt').decode().splitlines() if v.split('#')[0] in test]
    rng.shuffle(pool)
    selected={r['flickr'].split('#')[0] for source in ('context79','figure80','enact81','consensus82','ground83','stage84','folio85','relay86','cutwork87','infill88','atlas89') for r in json.loads(Path('../'+source+'/holdout.json').read_text()) if 'flickr' in r}
    selected.update(r['flickr'].split('#')[0] for r in json.loads(Path('../cutwork87/confirm.json').read_text()) if 'flickr' in r)
    selected.update(r['flickr'].split('#')[0] for r in json.loads(Path('../infill88/confirm.json').read_text()) if 'flickr' in r)
    selected.update(r['flickr'].split('#')[0] for r in json.loads(Path('../atlas89/focus.json').read_text()) if 'flickr' in r)
    selected.update(r['flickr'].split('#')[0] for r in local if 'flickr' in r)
    for fid,t in pool:
        name=fid.split('#')[0]
        if name in selected:continue
        t=t.strip()
        if t.lower() not in used and 0<len(t)<=350 and allowed(t):
            add(t,'flickr',flickr=fid);selected.add(name)
        if len(items)==2*n:break
    print('Flickr8k',len(items),flush=True)
    assert len(items)==2*n
    seen=set(skip['image'])
    rng.shuffle(valid)
    for r in valid:
        i=r['image_id'];t=r['caption'].strip()
        if i in seen or t.lower() in used or not 0<len(t)<=350 or not allowed(t):continue
        seen.add(i)
        add(t,'coco',image=i,caption=r['id'])
        if len(items)==4*n:break
    print('Broad',len(items),flush=True)
    assert len(items)==4*n
    assert not any(t['group']=='flickr' and t['text'].lower() in train for t in items)
    if confirm:return items
    # Diagnostic sample with two distinct named COCO classes.
    with zipfile.ZipFile('anno.zip') as z:
        ann=json.load(z.open('annotations/instances_val2017.json'))
    classes={q['id']:q['name'] for q in ann['categories']}
    extra={'person':'man woman child boy girl player surfer skier rider adult lady guy men women children people kid gentleman spectator pedestrian worker customer cyclist biker motorcyclist skateboarder skater snowboarder batter catcher pitcher toddler chef chef cook traveler crowd farmer couple driver passenger',
           'sports ball':'ball','dining table':'table','airplane':'plane','couch':'sofa',
           'refrigerator':'fridge','tv':'television','donut':'doughnut','bicycle':'bike cycle',
           'motorcycle':'motorbike','cell phone':'phone','tennis racket':'racket racquet'}
    area={q['id']:q['width']*q['height'] for q in ann['images']}
    labels=defaultdict(lambda:defaultdict(list))
    for r in ann['annotations']:
        i=r['image_id']
        if not r['iscrowd'] and r['area']/area[i]>.003:
            labels[i][classes[r['category_id']]].append(r['bbox'])
    examples=[]
    fresh=set(seen)
    for person in (True,):
        count=0;repeats=defaultdict(int)
        for r in valid:
            i=r['image_id'];t=r['caption'].strip()
            if i in fresh or t.lower() in used:continue
            names=[]
            for c,boxes in labels[i].items():
                hits=[m.start() for w in [c]+extra.get(c,'').split() if (m:=re.search(r'\b'+w+r'(?:s|es)?\b',t,re.I))]
                if hits:names.append((min(hits),c))
            if len(names)<2 or any(v=='person' for _,v in names)!=person:continue
            names=[v for _,v in sorted(names,key=lambda k:(k[1]!='person',k[0]))[:2]]
            pair=tuple(sorted(names))
            if repeats[pair]>=4 or not allowed(t):continue
            fresh.add(i);used.add(t.lower());similar.append(signature(t));repeats[pair]+=1
            examples.append(dict(index=len(examples),text=t,image=i,caption=r['id'],prior_image=i in skip['image'],pair=names,
                boxes=[max(labels[i][c],key=lambda b:b[2]*b[3]) for c in names],instances=[len(labels[i][c]) for c in names],seeds=[rng.randrange(2**31) for _ in range(2)]))
            count+=1
            if count==16:break
        print('Pairs',person,count,flush=True)
    assert len(examples)==16
    old=json.loads(Path('../atlas89/natural.json').read_text())[16:]
    for q in old:q['previous']=True
    for q in examples:q['previous']=False
    examples=old+examples
    for i,q in enumerate(examples):q['index']=i
    print('Total',len(examples),flush=True)
    Path('natural.json').write_text(json.dumps(examples,indent=1)+'\n')
    broad=items

    items=[]
    if broad:
        for j,(name,digest) in enumerate([('color','1634259756dbc77d13093d907d414480080ec9790a8c97ad09efaea7b2534f2d'),('texture','fbb5363515b4a28009e360afaaaf389d2dd2289e50dbb0c6ef4ea0c7fe4f3d4f')]):
            f=Path(name+'.txt')
            if not f.exists():urllib.request.urlretrieve("https://raw.githubusercontent.com/Karine-Huang/T2I-CompBench/main/examples/dataset/"+name+"_val.txt",f)
            assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
            pool=list(enumerate(f.read_text().splitlines()))
            rng.shuffle(pool)
            for i,raw in pool:
                t=raw.strip()
                m=re.fullmatch(r'(?:a )?([a-z]+) ([a-z ]+) and (?:a )?([a-z]+) ([a-z ]+)',t)
                if not m:continue
                a,x,b,y=m.groups()
                if a==b or x==y:continue
                u=t[:m.start(1)]+b+t[m.end(1):m.start(3)]+a+t[m.end(3):]
                if any(v in used or not allowed(v) for v in (t,u)):continue
                key=len(items)//2
                add(t,name,attribute=i,variant=0,pair_id=key)
                add(u,name,attribute=i,variant=1,pair_id=key)
                items[-1]['seeds']=items[-2]['seeds']
                if len(items)==32*(j+1):break
            print('Matched',name,len(items))
            assert len(items)==32*(j+1)
    Path('focus.json').write_text(json.dumps(items,indent=1)+'\n')
    return broad

if __name__=='__main__':
    import sys
    confirm='--confirm' in sys.argv
    result=json.dumps(sample(confirm),indent=1)+'\n'
    f=Path('confirm.json' if confirm else 'holdout.json')
    if f.exists():assert f.read_text()==result
    f.write_text(result)
    print('DONE',hashlib.sha256(result.encode()).hexdigest())
