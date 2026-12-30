"""Recompute paired metrics and verify foreground and backdrop invariants."""
from pathlib import Path
import json,numpy as np
from build import packed
from prompts import manifest

METHODS=['gather','site','shadow','light','anchor','reference']
def summary(x,group):
    rng=np.random.default_rng(3092)
    a=np.asarray(x,float)
    def draw(v,n):return rng.choice(v,(n,len(v))).mean(1)
    if group=='all':res=(draw(a[:48],10000)+draw(a[48:],10000))/2
    else:res=draw(a,10000)
    return [float(a.mean()),*map(float,np.percentile(res,[2.5,97.5]))]
def read(file):return json.loads(Path(file+'.json').read_text())
def main():
    ps=manifest()
    assert len({p['text'] for p in ps})==len(ps)==96
    assert len({p['image'] for p in ps[48:]})==48
    with packed('archive') as ar:
        t={(r['method'],r['key']):r for r in map(json.loads,ar.extractfile('traces.jsonl'))}
        s={(r['method'],r['key']):r for r in json.load(ar.extractfile('scores.json'))}
        hashes={k:h for h,k in (row.decode().split() for row in ar.extractfile('hashes.txt'))}
        refs=list(map(json.loads,ar.extractfile('reference_run.jsonl')))
    assert len(t)==960 and len(s)==len(hashes)==1152 and len(refs)==192
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    png=lambda m,k:hashes[m+'/'+k+'.png']
    q=lambda m,k:t[m,k]['program']
    def core(u):return {k:v for k,v in u.items() if k not in ('mode','integration')}
    for k,r in zip(keys,refs):
        p=ps[int(k[:2])]
        assert p['index']==r['index'] and p['seeds'][int(k[-1])]==r['seed']
        base=q('gather',k)
        c=q('anchor',k)['integration']
        assert c['fit']['after']>=c['fit']['before']
        for m in METHODS[:-1]:
            u=q(m,k)
            assert t[m,k]['seed']==r['seed'] and u['mode']==m and u['text']==p['text']
            assert core(u)==core(base)
            if m!='gather':
                assert u['integration']==dict(c,cast=int(m in ('shadow','anchor')),bounce=int(m in ('light','anchor')))
        if c['fit']['translation']==[0,0]:assert png('site',k)==png('gather',k),k
        if not base['objects']:assert len({png(m,k) for m in METHODS[:-1]})==1
    results={'groups':{}}
    for group in ('parti','coco','all'):
        take=[k for k in keys if group=='all' or ps[int(k[:2])]['group']==group]
        res=results['groups'][group]={}
        cfg=[q('anchor',k)['integration'] for k in take]
        res['effect']=dict(moved=sum(a['fit']['translation']!=[0,0] for a in cfg),
            shifted_px=float(np.mean([np.linalg.norm(a['fit']['translation']) for a in cfg])),
            known=sum(any(l['model']!='*' for l in a['layers']) for a in cfg),
            objects=sum(len(a['layers']) for a in cfg),
            active=sum(png('gather',k)!=png('anchor',k) for k in take),
            shadow=sum(png('site',k)!=png('shadow',k) for k in take),
            light=sum(png('site',k)!=png('light',k) for k in take))
        vals={}
        for m in METHODS:
            a=[s[m,k] for k in take]
            raw={'correct':[r['rank']==1 for r in a],'within':[r['within']==1 for r in a],
                 'align':[r['align'] for r in a],'aesthetic':[r['aesthetic'] for r in a],
                 'margin':[r['margin'] for r in a],
                 'diversity':[s[m,k[:-1]+'0']['seed_distance'] for k in take]}
            v=vals[m]={f:np.array(z,float).reshape(-1,2).mean(1) for f,z in raw.items()}
            res[m]=dict(n=len(a),hits=sum(raw['correct']),subset_hits=sum(raw['within']),
                        unique=len({png(m,k) for k in take}),
                        empty=None if m=='reference' else sum(not q(m,k)['objects'] for k in take),
                        **{f:float(z.mean()) for f,z in v.items()})
        for m,b in [('site','gather'),('light','site'),('shadow','site'),('anchor','site'),
                    ('anchor','gather'),('anchor','shadow'),('anchor','light'),('anchor','reference')]:
            res[m+'_minus_'+b]={f:summary(z-vals[b][f],group) for f,z in vals[m].items()}
        print(group,[res[m]['hits'] for m in METHODS],res['effect'])
    results['time_ms']={}
    for m,f in [('reference','reference_ms'),('anchor','export_ms')]:
        d=read(f)
        assert set(d)=={m+'/'+k+'.png' for k in keys}
        results['time_ms'][m]=np.percentile(list(d.values()),[50,95]).tolist()
    results['memory']=dict(anchor=max(r['rss'] for (m,k),r in t.items() if m=='anchor'),
        reference=max(r['rss_kb'] for r in refs)*1024,cuda=max(r['peak_gpu'] for r in refs))
    results['pixels']={m:{k:v for k,v in r.items() if k!='closest'} for m,r in read('pixels').items()}
    Path('report.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
