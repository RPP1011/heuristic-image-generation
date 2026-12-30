"""Matched direction swaps, natural relations and open captions."""
import json,zipfile,random,hashlib
from pathlib import Path
from fit import lexicon,triples
HERE=Path(__file__).resolve().parent
def manifest():return json.loads((HERE/'prompts.json').read_text())
def select():
    rng=random.Random(910342)
    # Neither side is restricted to the 80 annotated object categories.
    names='teapot violin crown cactus pineapple guitar sailboat camera frog owl ladder apple helicopter elephant donut bicycle fish train mushroom airplane cake dog chair umbrella hammer clock pencil key house cat flower cup rabbit car castle tree shoe banana laptop butterfly bed star moon horse duck bus tent cloud'.split()
    assert len(names)==48 and len(set(names))==48
    atlas=set(json.loads(Path('../strokes/data_hashes.json').read_text())['vectors'])
    assert not set(names)-atlas
    rng.shuffle(names);rows=[]
    for j,(a,b) in enumerate(zip(names[::2],names[1::2])):
        axis=j%2
        phrases=[['to the left of','to the right of'],['above','below']][axis]
        ca,cb=('red','blue') if j%4<2 else ('blue','red')
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for sign,rel in zip((-1,1),phrases):
            rows.append(dict(index=len(rows),text=f'A {ca} {a} {rel} a {cb} {b} on a plain white background.',
                group='swap',a=a,b=b,color=ca,axis=axis,sign=sign,seeds=seeds))
    seen={p['image'] for d in ['clay/external','clay/people','grip','ink'] for p in json.loads((HERE/'..'/d/'prompts.json').read_text())}
    with zipfile.ZipFile('anno.zip') as z:
        records=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda r:r['id'])
        ann=json.load(z.open('annotations/instances_val2017.json'))
    labels={c['id']:c['name'] for c in ann['categories']}
    classes={r['id']:set() for r in ann['images']}
    for r in ann['annotations']:
        if not r['iscrowd']:classes[r['image_id']].add(labels[r['category_id']])
    words,pattern=lexicon(labels.values());rng.shuffle(records)
    for rels in [['on','on top of','above','over','below','under'],['beside','near','against'],['in front of','behind','inside']]:
        n=0
        for c in records:
            i=c['image_id'];text=c['caption'].strip()
            if i in seen:continue
            match=next(((a,r,b) for a,r,b in triples(text,words,pattern)
                if r in rels and a in classes[i] and b in classes[i] and a in atlas and b in atlas),None)
            if not match:continue
            a,r,b=match
            seen.add(i)
            rows.append(dict(index=len(rows),text=text,group='coco',image=i,caption=c['id'],a=a,b=b,rel=r,
                seeds=[rng.randrange(2**31) for _ in range(2)]))
            n+=1
            if n==8:break
        assert n==8
    for c in records:
        i=c['image_id']
        if i in seen:continue
        seen.add(i)
        rows.append(dict(index=len(rows),text=c['caption'].strip(),image=i,caption=c['id'],group='random',
                         seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(rows)==96:break
    assert len(rows)==len({r['text'] for r in rows})==96
    return rows
if __name__=='__main__':
    raw=json.dumps(select(),indent=2)+'\n'
    if Path('prompts.json').exists():assert Path('prompts.json').read_text()==raw
    Path('prompts.json').write_text(raw)
    print(hashlib.sha256(raw.encode()).hexdigest())
