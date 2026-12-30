"""Audit matched controls, pair direction reversals, aggregate tests and costs."""
from build import packed
from prompts import manifest
import json,numpy as np
from pathlib import Path
METHODS=['fusion','natural','grain','wash','inlay','reference']
def get(name):return json.loads(Path(name+'.json').read_text())

def summary(x,group):
    x=np.asarray(x,float)
    rng=np.random.default_rng(954)
    def draw(a):
        return rng.choice(a,(10000,len(a))).mean(axis=1)
    def both(a):
        # Preserve the two directions, the two seeds and the axis balance.
        a=a.reshape(24,2).mean(1)
        return (draw(a[::2])+draw(a[1::2]))/2
    def coco(a):return sum(draw(a[i:i+8]) for i in range(0,24,8))/3
    if group=='all':v=(2*both(x[:48])+coco(x[48:72])+draw(x[72:]))/4
    elif group=='coco':v=coco(x)
    elif group=='swap':v=both(x)
    elif group=='pairs':v=(draw(x[::2])+draw(x[1::2]))/2
    else:v=draw(x)
    return [float(x.mean()),*map(float,np.percentile(v,[2.5,97.5]))]

def main():
    ps=manifest()
    ids={r['image'] for r in ps[48:]}
    assert len(ids)==48 and not ids.intersection(p['id'] for p in json.loads(Path('../clay/poses.json').read_text()))
    with packed('archive') as a:
        traces={(r['method'],r['key']):r for r in map(json.loads,a.extractfile('traces.jsonl'))}
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        refs=list(map(json.loads,a.extractfile('reference_run.jsonl')))
    keys=[f"{i:02d}-{s}" for i in range(96) for s in (0,1)]
    assert len(scores)==len(hashes)==1152 and len(traces)==960 and len(refs)==192
    def plan(m,k):return traces[m,k]['program']
    def png(m,k):return hashes[m+'/'+k+'.png']
    def prompt(k):return ps[int(k[:-2])]
    def base(q):
        return dict(q,mode='compose',objects=[{k:v for k,v in o.items() if k not in ('photo','regions')} for o in q['objects']])
    contexts=[]
    sources=get('../fusion/sources')
    used=set()
    areas=[];budgets=[];changes=0
    for k,row in zip(keys,refs):
        p=prompt(k)
        assert p['index']==row['index'] and p['seeds'][int(k[-1])]==row['seed']
        q=base(plan('fusion',k))
        layers=[o['photo'] for o in plan('fusion',k)['objects'] if 'photo' in o]
        if layers:contexts.append(k)
        for layer in layers:
            assert len(set(s['image'] for s in layer['sources']))==3
            assert max(layer['weights'])<=.500001 and abs(sum(layer['weights'])-1)<1e-7
            used.update(s['image'] for s in layer['sources'])
        for m in METHODS[:-1]:
            u=plan(m,k)
            assert traces[m,k]['seed']==row['seed']
            assert u['mode']==m and u['text']==p['text'] and base(u)==q
            if not layers:assert png(m,k)==png('fusion',k)
        def blocks(m):return [o for o in plan(m,k)['objects'] if 'photo' in o]
        assert all(len(blocks(m))==len(layers) for m in METHODS[:-1])
        if not any(o['photo']['tint'] for o in blocks('inlay')):
            assert png('inlay',k)==png('grain',k)==png('wash',k)
        for i,item in enumerate(blocks('inlay')):
            assert item['photo']==blocks('fusion')[i]['photo']==blocks('wash')[i]['photo']
            assert dict(item['photo'],tint=None)==blocks('natural')[i]['photo']==blocks('grain')[i]['photo']
            region=item['regions']
            def ops(m):return blocks(m)[i]['regions']['ops']
            def no_color(m):return [dict(op,tint=None) for op in ops(m)]
            assert no_color('wash')==no_color('inlay')==no_color('grain')
            assert len(region['ops'])==16 and all(op['source'] in op['alternatives'] for op in region['ops'])
            assert sum(op['pixels'] for op in region['ops'])==region['area']
            def amount(m):return sum(r['pixels']*r['tint'] for r in ops(m))/region['area']
            assert amount('grain')==0 and abs(amount('wash')-amount('inlay'))<1e-10
            if item['photo']['tint']:
                areas.append(region['coverage']);budgets.append(amount('inlay'))
        changes+=int(png('inlay',k)!=png('wash',k))
        if p['group']=='swap':
            assert [o['category'] for o in q['objects']]==[p['a'],p['b']]
            reverse=f"{p['index']^1:02d}-{k[-1]}"
            for m in METHODS[:-1]:
                def identity(key):
                    return [{a:b for a,b in o.items() if a not in ['xy','scale']} for o in plan(m,key)['objects']]
                assert identity(k)==identity(reverse)
    assert not used.intersection(ids)
    stats={'groups':{},'active':{g:sum(prompt(k)['group']==g for k in contexts) for g in ['swap','coco','random']}}
    views=[q for v in sources.values() for q in v]
    all_ids=[r['image'] for v in views for r in v['sources']]
    assert len(all_ids)==len(set(all_ids))==len(views)*3 and not ids.intersection(all_ids)
    stats['training']=dict(categories=sum(bool(v) for v in sources.values()),views=len(views),
        sources=len(all_ids),used=len(used),both_layers=sum(sum('photo' in o for o in plan('fusion',k)['objects'])==2 for k in keys[:96]),
        nearest_rmse=np.percentile([v['diagnostic']['min_rmse'] for v in views],[0,25,50,75,100]).tolist())
    stats['tint']=dict(layers=len(areas),changed=changes,coverage=np.percentile(areas,[0,50,100]).tolist(),mean_strength=float(np.mean(budgets)))
    fields=['both','color_pass','assignment','exact','joint','strict','direction']
    for group in ['swap','coco','random','all']:
        take=[k for k in keys if group=='all' or prompt(k)['group']==group]
        res=stats['groups'][group]={}
        all_vals={}
        for m in METHODS:
            s=[scores[m,k] for k in take]
            v=dict(correct=[r['rank']==1 for r in s],
              align=[r['align'] for r in s],aesthetic=[r['aesthetic'] for r in s],
              diversity=[scores[m,k[:-1]+'0']['seed_distance'] for k in take])
            if group=='swap':
                for field in fields:v[field]=[r[field] for r in s]
                v['pair_correct']=[r['pair_rank']==1 for r in s]
            vals=all_vals[m]={k:np.asarray(u,float).reshape(-1,2).mean(1) for k,u in v.items()}
            row=res[m]={k:float(a.mean()) for k,a in vals.items()}
            row.update(n=len(s),unique=len(set(png(m,k) for k in take)),
                       empty=None if m=='reference' else sum(not plan(m,k)['objects'] for k in take),
                       counts={k:int(sum(v[k])) for k in v if k in fields+['correct','pair_correct']})
        for m,b in [('grain','natural'),('wash','grain'),('inlay','grain'),('inlay','wash'),('inlay','fusion'),('inlay','reference')]:
            res[m+'_minus_'+b]={k:summary(x-all_vals[b][k],group) for k,x in all_vals[m].items()}
        print(group,[res[m]['counts']['correct'] for m in METHODS])
    paired=stats['reversals']={}
    for m in METHODS:
        paired[m]={}
        for field in fields:
            y=np.asarray([scores[m,k][field] for k in keys[:96]]).reshape(24,2,2).all(1)
            paired[m][field]=dict(horizontal=int(y[::2].sum()),vertical=int(y[1::2].sum()),
                                   total=int(y.sum()),interval=summary(y.mean(1),'pairs'))
            if field=='joint':print(m,'both directions pass',int(y.sum()),'of 48')
    stats['comparisons']={}
    for other in ['fusion','wash','natural','reference']:
        for field in ['color_pass','exact','joint','strict']:
            def passes(m):return np.asarray([scores[m,k][field] for k in keys[:96]]).reshape(24,2,2).all(1).mean(1)
            stats['comparisons'][other+'_'+field]=summary(passes('inlay')-passes(other),'pairs')
    stats['time_ms']={}
    for m in ['reference','inlay']:
        if m=='inlay':t=get('export_ms')
        else:t=get('reference_ms')
        assert set(t)=={m+'/'+k+'.png' for k in keys}
        v=list(t.values())
        stats['time_ms'][m]=dict(mean=float(np.mean(v)),median_p95=np.percentile(v,[50,95]).tolist())
    stats['memory']=dict(inlay=max(r['rss'] for (m,k),r in traces.items() if m=='inlay'),
        reference=max(r['rss_kb'] for r in refs)*1024,cuda=max(r['peak_gpu'] for r in refs))
    stats['pixels']={m:{k:v for k,v in row.items() if k not in ['details','closest']} for m,row in get('pixels').items()}
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main()
