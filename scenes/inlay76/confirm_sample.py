"""Sample previously unused DrawBench, COCO validation and T2I-CompBench prompts with fixed seeds."""
from pathlib import Path
import re,random,json,csv,hashlib,zipfile,urllib.request
from collections import defaultdict

def sample():
    skip=json.loads(Path('../motif/exclude.json').read_text())
    used=set(skip['text'])
    raw=Path('draw.csv')
    assert hashlib.sha256(raw.read_bytes()).hexdigest()=='5f50241927354d1879b5b0b27cd3c83e8e6816a19fcc9c559053e8d09781c392'
    for p in json.loads(Path('../motif/holdout.json').read_text())+json.loads(Path('../motif/confirm/holdout.json').read_text())+json.loads(Path('../splice55/holdout.json').read_text())+json.loads(Path('../stencil/holdout.json').read_text())+json.loads(Path('../stencil/natural.json').read_text())+json.loads(Path('../stencil/focus.json').read_text())+json.loads(Path('../pivot57/holdout.json').read_text())+json.loads(Path('../pivot57/natural.json').read_text())+sum((json.loads(Path('../graft58/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum((json.loads(Path('../contrast59/'+g+'.json').read_text()) for g in ('holdout','natural','focus')),[])+sum([json.loads(Path('../'+f+'.json').read_text()) for f in ('stream62/holdout','stream62/focus','scope63/contrast','scope63/confirm','gesture64/holdout','gesture64/natural','vista65/holdout','vista65/natural','constellation66/holdout','constellation66/natural','constellation66/focus','contour67/holdout','contour67/natural','lexicon68/holdout','lexicon68/natural','lexicon68/focus','attach69/holdout','attach69/natural','attach69/focus','marks70/holdout','marks70/natural','alloy71/holdout','alloy71/natural','tessera72/holdout','tessera72/natural','grip73/holdout','grip73/natural','fresco74/holdout','fresco74/natural','glaze75/holdout','glaze75/natural','glaze75/extra')],[]):
        used.add(p['text'].lower())
        if 'image' in p:skip['image'].append(p['image'])
        if 'row' in p:skip['row'].append(p['row'])
    signature=lambda t:set(re.findall('[a-z0-9]+',t.lower()))
    def allowed(t):
        if re.search(r'\b(naked|nudity|nude|topless|lingerie|sexual|porn|unclothed|nudes|bikini|bare|shirtless|bathing suit|nakedness|swimwear|bikinis|no shirt|without a shirt|sex|underwear|breasts?|undressed|bathing|swimsuit|erotic\w*|bondage|stripper|boudoir|diapers?|bath|bathtub)\b',t,re.I):return False
        a=signature(t)
        return all(len(a&b)<.8*max(1,len(a|b)) for b in similar if len(b)>=.8*len(a) and len(a)>=.8*len(b))
    similar=[signature(t) for t in sorted(used)]
    for f in ('holdout','natural'):
        for p in json.loads(Path(f+'.json').read_text()):
            used.add(p['text'].lower());similar.append(signature(p['text']))
    rng=random.Random(761103)
    pool=list(enumerate(Path('spatial.txt').read_text().splitlines()))
    rng.shuffle(pool)
    examples=[];counts=defaultdict(int)
    for i,line in pool:
        t=line.strip()
        m=re.fullmatch(r'an? (.+?) on the (left|right|top|bottom) of an? (.+?)[.]?',t)
        if not m:continue
        a,d,b=m.groups()
        if counts[d]>=8 or a==b or t.lower() in used or not allowed(t):continue
        counts[d]+=1
        used.add(t.lower());similar.append(signature(t))
        examples.append(dict(index=len(examples),text=t,group='spatial',spatial_row=i,
            nouns=[a,b],direction=d,seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(examples)==32:break
    print('directions',dict(counts))
    assert len(examples)==32
    Path('confirm.json').write_text(json.dumps(examples,indent=1)+'\n')
if __name__=='__main__':sample()
