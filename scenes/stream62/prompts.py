"""Build held-out color and noun composition challenges."""
from graft import *
import zipfile
def sample():
    rng=random.Random(8073839)
    with zipfile.ZipFile('anno.zip') as archive:
        train=json.load(archive.open('annotations/captions_train2017.json'))
    exclude=read('../motif/exclude')
    seen={a['caption'].strip().lower() for a in train['annotations']}|set(exclude['text'])
    anchors=['chair','apple','bicycle','bowl','vase','clock']
    co={a:set() for a in anchors}
    for r in train['annotations']:
        words=set(normalize(r['caption']).split())
        for w in words.intersection(co):co[w].update(words)
    del train
    for file in ('../motif/holdout','../motif/confirm/holdout','../splice55/holdout',
                 '../stencil/focus','../stencil/holdout','../stencil/natural','../pivot57/holdout','../pivot57/natural','../graft58/holdout','../graft58/natural','../graft58/focus' ,'../contrast59/holdout','../contrast59/natural','../contrast59/focus','holdout'):
        for c in read(file):
            seen.add(c['text'].lower().strip())
    named=supplied()
    names=read('names')
    # Sample frequent and rare groups without inspecting the inferred vocabulary or any images.
    sizes=read('../graft58/evidence')
    tested={r['target'] for r in read('../graft58/focus')+read('../contrast59/focus')}
    pool={}
    for c,labels in names.items():
        if c in tested:continue
        for w in labels:
            if not re.fullmatch('[a-z]{3,}',w) or w.endswith('s') or named.get(normalize(w))!=c:continue
            if w in ('underwear','lingerie','bra','diaper','panty','gun','rifle','pistol','bikini','nude','swimsuit','nipple','thong','robe','bath','bathtub','breast','toilet','urinal'):continue
            if w not in pool.values() and w not in anchors:pool[c]=w;break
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
    for name,rows in [('focus',focus)]:
        if Path(name+'.json').exists():assert read(name)==rows
        Path(name+'.json').write_text(json.dumps(rows,indent=1)+'\n')
    print('PROMPTS')
if __name__=='__main__':sample()
