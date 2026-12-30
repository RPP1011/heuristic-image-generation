"""Recompute diagnostics and clustered paired intervals from published evidence."""
import json
from pathlib import Path
import numpy as np
from build import packed,read
from prompts import HELD,SEEN,manifest

METHODS=['prior','chords','direct','transfer','support','reference']
def get(name):return json.loads(Path(name+'.json').read_text())
def summary(x,group):
    a=np.asarray(x,float)
    rng=np.random.default_rng(610237)
    def boot(v):return rng.choice(v,(10000,len(v))).mean(1)
    if group=='relations':sample=boot(a.reshape(12,2).mean(1))
    elif group=='all':
        sample=(boot(a[:24].reshape(12,2).mean(1))+sum(boot(a[i:i+24]) for i in [24,48,72]))/4
    else:sample=boot(a)
    return [float(a.mean()),*map(float,np.percentile(sample,[2.5,97.5]))]

def main():
    prompts=get('prompts')
    assert prompts==manifest()
    bank=read('base')
    assert not set(bank['alphabetClasses']).intersection(HELD+SEEN)
    assert not set(bank['programs']).intersection(HELD)
    assert set(read('extra'))==set(HELD)
    with packed('archive') as a:
        rows={(r['method'],r['key']):r for r in map(json.loads,a.extractfile('traces.jsonl'))}
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        refs=list(map(json.loads,a.extractfile('reference_run.jsonl')))
    keys=[f'{i:02d}-{s}' for i in range(96) for s in (0,1)]
    assert len(scores)==len(hashes)==1152 and len(rows)==960 and len(refs)==192
    def plan(m,k):return rows[m,k]['program']
    def objects(m,k):return plan(m,k)['objects']
    def png(m,k):return hashes[m+'/'+k+'.png']
    for k in keys:
        for m in METHODS[:-1]:
            assert rows[m,k]['seed']==prompts[int(k[:2])]['seeds'][int(k[-1])]
            if m in ('chords','direct','transfer'):
                assert all(o['name'] in bank['programs'] for o in objects(m,k))
        def shape(m):
            return [(o['name'],o['fit'],o['xy'],o['center'],o['scale'],o['ink'],
                     [[a['to'] for a in op['arcs']] for op in o['ops']]) for o in objects(m,k)]
        assert shape('chords')==shape('transfer')
        if 48<=int(k[:2])<72:assert png('transfer',k)==png('support',k)
    stats={'groups':{}}
    for group in ['relations','held','seen','open','all']:
        take=[k for k in keys if group=='all' or prompts[int(k[:2])]['group']==group]
        g=stats['groups'][group]={}
        values={}
        for m in METHODS:
            s=[scores[m,k] for k in take]
            z=dict(top1=[r['rank']==1 for r in s],align=[r['align'] for r in s],aesthetic=[r['aesthetic'] for r in s],
                   diversity=[scores[m,k[:-1]+'0']['seed_distance'] for k in take])
            # An unpainted field can rank first under CLIP. Track these separately.
            present=[m=='reference' or bool(objects(m,k)) for k in take]
            z['nonempty_top1']=[a and b for a,b in zip(present,z['top1'])]
            if group in ['held','seen']:
                z.update(noun=[r['noun_rank']==1 for r in s],noun5=[r['noun_rank']<=5 for r in s])
                z['nonempty_noun']=[a and b for a,b in zip(present,z['noun'])]
            if group=='relations':
                for field in ['position','margin']:
                    z[field]=[float(r[field]>0)+.5*(r[field]==0) for r in s]
            v=values[m]={k:np.array(u,dtype=float).reshape(-1,2).mean(1) for k,u in z.items()}
            row=g[m]={k:float(a.mean()) for k,a in v.items()}
            row.update(n=len(s),correct=sum(z['top1']),nonempty_correct=sum(z['nonempty_top1']),unique=len(set(png(m,k) for k in take)),
              empty=None if m=='reference' else sum(not objects(m,k) for k in take))
            if 'noun' in z:row.update(named=sum(z['noun']),nonempty_named=sum(z['nonempty_noun']),top5=sum(z['noun5']))
            if group=='relations':
                row['both_sides']=int((np.array(z['position']).reshape(12,2,2)==1).all(1).sum())
                row['both_captions']=int((np.array(z['margin']).reshape(12,2,2)==1).all(1).sum())
                if m in ['chords','direct','support','transfer']:
                    row['two_objects']=sum(len(objects(m,k))==2 for k in take)
        for m,b in [('transfer','direct'),('transfer','prior'),('transfer','chords'),
                    ('support','transfer'),('transfer','reference'),('support','reference')]:
            g[m+'_minus_'+b]={f:summary(v-values[b][f],group) for f,v in values[m].items()}
        print(group,[g[m]['correct'] for m in METHODS])
    stats['held']=[]
    for i,name in enumerate(HELD,24):
        ks=[f'{i:02d}-{s}' for s in (0,1)]
        donor=[o['name'] for o in objects('transfer',ks[0])]
        stats['held'].append(dict(name=name,donor=donor,guesses={m:[scores[m,k]['noun_guess'] for k in ks]
                                 for m in ['transfer','support','reference']}))
    stats['memory']=dict(transfer=max(r['rss'] for (m,k),r in rows.items() if m=='transfer'),
        reference=max(r['rss_kb'] for r in refs)*1024,cuda=max(r['peak_gpu'] for r in refs))
    stats['time_ms']={}
    for m,file in [('transfer','export_ms'),('reference','reference_ms')]:
        if Path(file+'.json').exists():
            t=get(file)
            assert set(t)=={m+'/'+k+'.png' for k in keys}
            stats['time_ms'][m]=dict(mean=float(np.mean(list(t.values()))),median_p95=np.percentile(list(t.values()),[50,95]).tolist())
    if Path('neighbors.json').exists():
        rows2=get('neighbors')
        stats['reuse']={}
        for m in ['transfer','support']:
            r=[v for v in rows2 if v['method']==m]
            assert len(r)==sum(len(objects(m,k)) for k in keys)
            assert m=='support' or not any(v['nearest'][0] in HELD for v in r)
            same=sum(v['nearest']==[v['name'],v['anchor']] for v in r)
            stats['reuse'][m]=dict(layers=len(r),anchor_nearest=same,
                nearest=np.percentile([v['cosine'] for v in r],[50,95,100]).tolist())
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main()
