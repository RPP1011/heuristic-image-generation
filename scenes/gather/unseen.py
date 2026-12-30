"""Unfiltered replication after freezing the new grouping operation."""
from pathlib import Path
import json,os,re,sys,random,zipfile
import broad
G=Path('gate').resolve()

def select():
    previous=['clay/external','clay/people','grip','ink','syntax','fusion','inlay','habitat','gather']
    seen={p['image'] for d in previous for p in json.loads((Path('..')/d/'prompts.json').read_text()) if 'image' in p}
    seen.update(r['image'] for r in json.loads(Path('../habitat/holdout.json').read_text()))
    with zipfile.ZipFile('anno.zip') as z:
        data=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda p:p['id'])
        train={p['caption'].strip().lower() for p in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
    rng=random.Random(5123691)
    rng.shuffle(data)
    rows=[]
    for r in data:
        t=r['caption'].strip();i=r['image_id']
        if i in seen or t.lower() in train:continue
        seen.add(i)
        rows.append(dict(index=len(rows),row=r['id'],image=i,text=t,group='unfiltered',
                         seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(rows)==96:break
    assert len({p['text'] for p in rows})==96
    G.mkdir(exist_ok=True)
    raw=json.dumps(rows,indent=1)+'\n'
    save=Path('holdout.json')
    if save.exists():assert save.read_text()==raw
    save.write_text(raw)
    (G/'prompts.json').write_text(raw)
    print(len(rows),'unfiltered prompts')

def score():
    os.chdir(G)
    broad.report=lambda:None
    broad.score()
    Path('broad.json').replace('../unseen.json')

def report():
    import numpy as np
    rows=json.loads(Path('unseen.json').read_text())
    ps=json.loads(Path('holdout.json').read_text())
    v={(r['method'],r['key']):r for r in rows}
    assert len(rows)==len(v)==576
    vals={}
    for m in ('habitat','gather','reference'):
        imgs=[v[m,f'{i:02d}-{j}'] for i in range(96) for j in (0,1)]
        for i,r in enumerate(imgs):
            p=ps[i//2]
            assert (r['row'],r['seed'])==(p['row'],p['seeds'][i%2])
        a=np.asarray([[r['rank']==1,r['align'],r['aesthetic'],r['distance']] for r in imgs])
        print(m,int(a[:,0].sum()),np.round(a.mean(0)[1:],5))
        vals[m]=a.reshape(96,2,4).mean(1)
    print('changed',sum(r['sha']!=v['habitat',r['key']]['sha'] for r in rows if r['method']=='gather'))
    rng=np.random.default_rng(32930)
    d=vals['gather']-vals['habitat']
    draws=d[rng.integers(0,96,size=(10000,96))].mean(1)
    print('gather minus habitat',np.round([d.mean(0),*np.percentile(draws,[2.5,97.5],axis=0)],5))
if __name__=='__main__':
    broad.B=G
    {'select':select,'render':broad.render,'reference':broad.reference,'score':score,
     'report':report}[sys.argv[1]]()
