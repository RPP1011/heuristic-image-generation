"""Additional natural-caption stress set, analyzed separately from uniform sampling."""
import json,re,random,zipfile
from pathlib import Path
from learn import mine,ALIASES,SOFT
def main():
    rows,_,_=mine('val')
    accepted={}
    for iid,a,b,_,_ in rows:
        if b not in SOFT:accepted.setdefault(iid,set()).add((a,b))
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(734520)
    previous=set();images=set()
    for folder in ('support','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    with zipfile.ZipFile('anno.zip') as z:
        def get(k):return json.loads(z.read('annotations/captions_'+k+'2017.json'))['annotations']
        previous.update(norm(r['caption']) for r in get('train'))
        captions=sorted(get('val'),key=lambda r:r['id'])
    rng.shuffle(captions)
    def mentions(name,txt):
        return any(' '+term+' ' in ' '+txt+' ' for term in [name,*[k for k,v in ALIASES.items() if v==name]])
    prompts=[]
    for r in captions:
        i=r['image_id']
        text=norm(r['caption'])
        if i in images or i not in accepted or text in previous:continue
        parts=re.split(r' (?:on|atop) ',text,maxsplit=1)
        if len(parts)!=2:continue
        for a,b in sorted(accepted[i]):
            if not mentions(a,parts[0]) or not mentions(b,parts[1]):continue
            images.add(i);previous.add(text)
            prompts.append(dict(index=len(prompts),image=i,caption_id=r['id'],text=r['caption'].strip(),
                                label=a,target=b,group='support',relation='on',
                                seeds=[rng.randrange(2**31) for _ in range(2)]))
            break
        if len(prompts)==32:break
    assert len(prompts)==32
    Path('observed').mkdir(exist_ok=True)
    Path('observed/prompts.json').write_text(json.dumps(prompts,indent=2)+'\n')
if __name__=='__main__':main()
