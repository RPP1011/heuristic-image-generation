"""Matched direction swaps, natural relations and open captions."""
import json,zipfile,random,hashlib
from pathlib import Path
import re,zipfile,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np

# These are token aliases and linker detection rules. No offset or axis labels.
ALIASES={'man':'person','woman':'person','men':'person','people':'person','girl':'person','boy':'person',
         'child':'person','children':'person','lady':'person','player':'person','dog':'dog','kitten':'cat',
         'puppy':'dog','table':'dining table','bike':'bicycle','motorbike':'motorcycle','sofa':'couch',
         'television':'tv','phone':'cell phone','ball':'sports ball','plant':'potted plant',
         'truck':'truck','racket':'tennis racket','tennis racquet':'tennis racket','bat':'baseball bat',
         'wine bottle':'bottle','plane':'airplane','aircraft':'airplane','plate':'plate','purse':'handbag'}
LINKS={
    'left of':['left of','left side of'], 'right of':['right of','right side of'],
    'above':['above'], 'below':['below','beneath'], 'under':['under','underneath'],
    'over':['over'], 'on top of':['on top of','atop'], 'on':['on','upon'],
    'near':['close to','by','near'], 'beside':['next to','beside','alongside','adjacent to'],
    'in front of':['in front of','in front'], 'behind':['behind'],
    'inside':['inside','in','within'], 'with':['with'], 'holding':['holding','holds','carrying','carries'],
    'riding':['riding','rides'], 'against':['against'], 'around':['around','surrounding'],
    'facing':['facing','faces'], 'and':['and']}
PHRASES={t:name for name,words in LINKS.items() for t in words}
LINK=re.compile(r'\b('+'|'.join(sorted(PHRASES,key=lambda s:-len(s)))+r')\b')
def lexicon(names):
    lex={v:v for v in sorted(names)}
    lex.update({a:b for a,b in ALIASES.items() if b in lex})
    for k,v in list(lex.items()):
        lex.setdefault(k+('es' if k.endswith(('s','ch','x')) else 's'),v)
    return lex,re.compile(r'\b('+'|'.join(map(re.escape,sorted(lex,key=lambda s:-len(s))))+r')\b')

def triples(text,lex,pattern):
    text=text.lower().replace('-',' ')
    nouns=list(pattern.finditer(text))
    for a,b in zip(nouns,nouns[1:]):
        u,v=lex[a[0]],lex[b[0]]
        if u==v:continue
        found=list(LINK.finditer(text,a.end(),b.start()))
        if not found:continue
        yield u,PHRASES[found[-1][0]],v


HERE=Path(__file__).resolve().parent
def manifest():return json.loads((HERE/'prompts.json').read_text())
def select():
    rng=random.Random(578194)
    # Common COCO and sketch vocabulary fixed before fitting.
    names=["airplane","apple","backpack","banana","bear","bed","bench","bicycle","bird","book","broccoli","bus","cake","car","carrot","cat","cell phone","chair","clock","couch","cow","cup","dog","donut","elephant","fire hydrant","giraffe","horse","keyboard","laptop","microwave","oven","pizza","sandwich","sheep","sink","skateboard","stop sign","suitcase","toaster","toilet","traffic light","train","truck","umbrella","vase","wine glass","zebra"]
    assert len(names)==48 and len(set(names))==48
    atlas=set(json.loads(Path('../strokes/data_hashes.json').read_text())['vectors'])
    assert not set(names)-atlas
    old={frozenset((p['a'],p['b'])) for d in ['syntax','fusion']
         for p in json.loads((HERE/'..'/d/'prompts.json').read_text())[:48]}
    while True:
        rng.shuffle(names)
        if not any(frozenset(pair) in old for pair in zip(names[::2],names[1::2])):break
    rows=[]
    for j,(a,b) in enumerate(zip(names[::2],names[1::2])):
        axis=j%2
        phrases=[['to the left of','to the right of'],['above','below']][axis]
        ca,cb=('red','blue') if j%4<2 else ('blue','red')
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for sign,rel in zip((-1,1),phrases):
            rows.append(dict(index=len(rows),text=f'A {ca} {a} {rel} a {cb} {b} on a plain white background.',
                group='swap',a=a,b=b,color=ca,axis=axis,sign=sign,seeds=seeds))
    seen={p['image'] for d in ['clay/external','clay/people','grip','ink','syntax','fusion'] for p in json.loads((HERE/'..'/d/'prompts.json').read_text()) if 'image' in p}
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
