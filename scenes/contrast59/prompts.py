"""Build composition challenges and a disjoint, doubly annotated natural-caption test."""
from graft import *
import zipfile,urllib.request
def sample():
    rng=random.Random(915732)
    z=Path('valid.zip')
    if not z.exists():
        urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip',z)
    assert sha(z.read_bytes())=='5cae9a3c79aadb667550c2b5dcf7f4d86e059a41ec91ef690225b667e28e9ba5'
    with zipfile.ZipFile(z) as handle:data=json.load(handle.open('lvis_v1_val.json'))
    labels={}
    for a in data['annotations']:
        labels.setdefault(a['image_id'],set()).add(str(a['category_id']))
    del data
    with zipfile.ZipFile('anno.zip') as archive:
        train=json.load(archive.open('annotations/captions_train2017.json'))
        captions=json.load(archive.open('annotations/captions_val2017.json'))['annotations']
    exclude=read('../motif/exclude')
    skip={a['id'] for a in train['images']}|set(exclude['image'])
    seen={a['caption'].strip().lower() for a in train['annotations']}|set(exclude['text'])
    anchors=['chair','apple','bicycle','bowl','vase','clock']
    co={a:set() for a in anchors}
    for r in train['annotations']:
        words=set(normalize(r['caption']).split())
        for w in words.intersection(co):co[w].update(words)
    del train
    for file in ('../motif/holdout','../motif/confirm/holdout','../splice55/holdout',
                 '../stencil/focus','../stencil/holdout','../stencil/natural','../pivot57/holdout','../pivot57/natural','../graft58/holdout','../graft58/natural','../graft58/focus','holdout'):
        for c in read(file):
            seen.add(c['text'].lower().strip());skip.add(c.get('image'))
    named=supplied()
    names=read('names')
    natural=[];rng.shuffle(captions)
    for r in captions:
        i=r['image_id'];text=r['caption'].strip()
        if i in skip or i not in labels or text.lower() in seen or not 0<len(text)<=350:continue
        if re.search(r'\b(naked|nude|nudity|topless|sexual|unclothed|porn)\b',text,re.I):continue
        s=' '+normalize(text)+' '
        tags=[c for c in sorted(labels[i]&set(names)) if any(' '+normalize(w)+' ' in s and named.get(normalize(w))==c for w in names[c])]
        if not tags:continue
        natural.append(dict(index=len(natural),image=i,caption=r['id'],text=text,targets=tags,seeds=[rng.randrange(2**31) for _ in range(2)]))
        seen.add(text.lower());skip.add(i)
        if len(natural)==48:break
    assert len(natural)==48
    print('natural',len(natural),len({t for p in natural for t in p['targets']}))
    # Sample frequent and rare groups without inspecting the inferred vocabulary or any images.
    sizes=read('../graft58/evidence')
    tested={r['target'] for r in read('../graft58/focus')}
    pool={}
    for c,labels in names.items():
        if c in tested:continue
        for w in labels:
            if not re.fullmatch('[a-z]{3,}',w) or w.endswith('s') or named.get(normalize(w))!=c:continue
            if w in ('underwear','lingerie','bra','diaper','panty','gun','rifle','pistol'):continue
            pool[c]=w;break
    focus=[]
    queue=sorted(pool,key=lambda k:(-sizes[k]['n'],int(k)))
    buckets=[queue[:len(queue)//2],queue[len(queue)//2:]]
    for b in buckets:rng.shuffle(b)
    for pair in range(24):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        anchor=anchors[pair%len(anchors)]
        for j in range(2):
            candidates=buckets[pair%2]
            c=next(c for c in reversed(candidates) if normalize(pool[c]) not in co[anchor])
            candidates.remove(c)
            for color in ['red','blue']:
                text=f'A {color} {pool[c]} to the left of a gray {anchor}.'
                assert text.lower() not in seen
                seen.add(text.lower())
                focus.append(dict(index=len(focus),pair=pair,target=c,term=pool[c],anchor=anchor,color=color,
                             stratum=['frequent','rare'][pair%2],text=text,seeds=seeds))
    for name,rows in [('natural',natural),('focus',focus)]:
        if Path(name+'.json').exists():assert read(name)==rows
        Path(name+'.json').write_text(json.dumps(rows,indent=1)+'\n')
    print('PROMPTS')
if __name__=='__main__':sample()
