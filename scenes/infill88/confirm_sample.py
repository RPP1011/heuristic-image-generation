"""Confirmation on Flickr8k and COCO after depletion of complex prompts."""
from pathlib import Path
import re,random,json,csv,hashlib,zipfile,urllib.request
from collections import defaultdict

def sample(confirm=True):
    skip=json.loads(Path('../motif/exclude.json').read_text())
    used=set(skip['text'])
    for p in json.loads(Path('../motif/holdout.json').read_text())+json.loads(Path('../motif/confirm/holdout.json').read_text())+json.loads(Path('../splice55/holdout.json').read_text())+json.loads(Path('../stencil/holdout.json').read_text())+json.loads(Path('../stencil/natural.json').read_text())+json.loads(Path('../stencil/focus.json').read_text())+json.loads(Path('../pivot57/holdout.json').read_text())+json.loads(Path('../pivot57/natural.json').read_text())+sum((json.loads(Path('../graft58/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum((json.loads(Path('../contrast59/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum([json.loads(Path('../'+f+'.json').read_text()) for f in ('stream62/holdout','stream62/focus','scope63/contrast','scope63/confirm','gesture64/holdout','gesture64/natural','vista65/holdout','vista65/natural','constellation66/holdout','constellation66/natural','constellation66/focus','contour67/holdout','contour67/natural','lexicon68/holdout','lexicon68/natural','lexicon68/focus','attach69/holdout','attach69/natural','attach69/focus','marks70/holdout','marks70/natural','alloy71/holdout','alloy71/natural','tessera72/holdout','tessera72/natural','grip73/holdout','grip73/natural','fresco74/holdout','fresco74/natural','glaze75/holdout','glaze75/natural','glaze75/extra','inlay76/holdout','inlay76/natural','inlay76/confirm','weave77/holdout','weave77/natural','tableau78/holdout','tableau78/natural','context79/holdout','context79/natural','figure80/holdout','figure80/natural','enact81/holdout','enact81/natural','enact81/focus','consensus82/holdout','consensus82/natural','consensus82/focus','ground83/holdout','ground83/natural','ground83/focus','stage84/holdout','stage84/natural','stage84/focus','folio85/holdout','folio85/natural','folio85/focus','relay86/holdout','relay86/natural','relay86/focus','cutwork87/holdout','cutwork87/natural','cutwork87/focus','cutwork87/confirm')],[]):
        used.add(p['text'].lower())
        if 'image' in p:skip['image'].append(p['image'])
        if 'row' in p:skip['row'].append(p['row'])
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
    rng=random.Random(8895438 if confirm else 8821343)
    n=12 if confirm else 24
    items=[]
    def add(text,group,**ids):
        used.add(text.lower());similar.append(signature(text))
        items.append(dict(index=len(items),text=text,group=group,seeds=[rng.randrange(2**31) for j in range(2)],**ids))
    with zipfile.ZipFile('flickr.zip') as z:
        test=set(z.read('Flickr_8k.testImages.txt').decode().splitlines())
        pool=[v.split('\t') for v in z.read('Flickr8k.token.txt').decode().splitlines() if v.split('#')[0] in test]
    rng.shuffle(pool)
    selected={r['flickr'].split('#')[0] for source in ('context79','figure80','enact81','consensus82','ground83','stage84','folio85','relay86','cutwork87') for r in json.loads(Path('../'+source+'/holdout.json').read_text()) if 'flickr' in r}
    selected.update(r['flickr'].split('#')[0] for r in json.loads(Path('../cutwork87/confirm.json').read_text()) if 'flickr' in r)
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
    return items
if __name__=='__main__':
    result=json.dumps(sample(),indent=1)+'\n'
    f=Path('confirm.json')
    if f.exists():assert f.read_text()==result
    f.write_text(result)
