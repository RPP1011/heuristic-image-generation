"""Independent replication on unfiltered COCO validation captions. Single text-only gate."""
from pathlib import Path
import json,os,re,sys,random,zipfile
import broad
G=Path('gate').resolve()

def route(text):
    from fit import ANCHORS
    labels={w for v in ANCHORS.values() for w in v}
    return 'habitat' if labels.intersection(re.findall('[a-z]+',text.lower())) else 'inlay'

def select():
    previous=['clay/external','clay/people','grip','ink','syntax','fusion','inlay','habitat']
    seen={p['image'] for d in previous for p in json.loads((Path('..')/d/'prompts.json').read_text()) if 'image' in p}
    with zipfile.ZipFile('anno.zip') as z:
        data=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda p:p['id'])
        train={p['caption'].strip().lower() for p in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
    rng=random.Random(821310)
    rng.shuffle(data)
    rows=[]
    for r in data:
        t=r['caption'].strip();i=r['image_id']
        if i in seen or t.lower() in train:continue
        seen.add(i)
        rows.append(dict(index=len(rows),row=r['id'],image=i,text=t,group=route(t),
                         seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(rows)==96:break
    assert len({p['text'] for p in rows})==96
    G.mkdir(exist_ok=True)
    raw=json.dumps(rows,indent=1)+'\n'
    save=Path('holdout.json')
    if save.exists():assert save.read_text()==raw
    save.write_text(raw)
    (G/'prompts.json').write_text(raw)
    print(sum(p['group']=='habitat' for p in rows),'with setting words')

def score():
    os.chdir(G)
    broad.report=lambda:None
    broad.score()
    Path('broad.json').replace('../dispatch.json')

def report():
    import numpy as np
    rows=json.loads(Path('dispatch.json').read_text())
    ps=json.loads(Path('holdout.json').read_text())
    v={(r['method'],r['key']):r for r in rows}
    assert len(rows)==len(v)==576
    ix=[]
    for i,p in enumerate(ps):
        for j in range(2):
            k=f'{i:02d}-{j}'
            for m in ('inlay','habitat','reference'):
                q=v[m,k]
                assert (q['category'],q['row'],q['seed'])==(p['group'],p['row'],p['seeds'][j])
            v['dispatch',k]=v[p['group'],k]
            ix.append(k)
    vals={}
    for m in ('inlay','habitat','dispatch','reference'):
        a=np.asarray([[r['rank']==1,r['align'],r['aesthetic'],r['distance']] for r in (v[m,k] for k in ix)])
        print(m,int(a[:,0].sum()),np.round(a.mean(0)[1:],5))
        vals[m]=a.reshape(96,2,4).mean(1)
    rng=np.random.default_rng(32930)
    for m in ('inlay','habitat'):
        d=vals['dispatch']-vals[m]
        draws=d[rng.integers(0,96,size=(10000,96))].mean(1)
        print('dispatch minus',m,np.round([d.mean(0),*np.percentile(draws,[2.5,97.5],axis=0)],5))
def sample():
    import sample
    sys.argv.pop(1)
    if len(sys.argv)<2 or '--mode' in sys.argv:raise ValueError('Supply a caption as the first argument')
    m=route(sys.argv[1])
    print('Using',m)
    sys.argv.extend(['--mode',m])
    sample.main()

if __name__=='__main__':
    broad.B=G
    {'select':select,'render':broad.render,'reference':broad.reference,'score':score,
     'report':report,'sample':sample}[sys.argv[1]]()
