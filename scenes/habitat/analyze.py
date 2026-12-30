"""Audit matched controls, paired settings, aggregate tests and costs."""
from build import packed
from prompts import manifest
import json,numpy as np
from pathlib import Path
METHODS=['inlay','blind','tone','patch','habitat','reference']
def get(name):return json.loads(Path(name+'.json').read_text())

def summary(x,group):
    x=np.asarray(x,float)
    rng=np.random.default_rng(954)
    def draw(a):
        return rng.choice(a,(10000,len(a))).mean(axis=1)
    def both(a):return draw(a.reshape(24,2).mean(1))
    def coco(a):return draw(a)
    if group=='all':v=(2*both(x[:48])+coco(x[48:72])+draw(x[72:]))/4
    elif group=='coco':v=coco(x)
    elif group=='swap':v=both(x)
    elif group=='pairs':v=draw(x)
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
    sources=get('sources')
    src=[r['image'] for v in sources.values() for r in v]
    assert len(set(src))==len(src)==4*len(sources) and not set(src).intersection(ids)
    def core(q):
        return {k:v for k,v in q.items() if k not in ['background','mode','text']}
    stats={'groups':{},'settings':len(sources),'photos':len(src)}
    for k,row in zip(keys,refs):
        p=prompt(k)
        assert p['index']==row['index'] and p['seeds'][int(k[-1])]==row['seed']
        q=plan('inlay',k)
        for m in METHODS[:-1]:
            u=plan(m,k)
            assert traces[m,k]['seed']==row['seed']
            assert u['mode']==m and u['text']==p['text'] and core(u)==core(q)
        bg=plan('habitat',k)['background']
        assert bg==plan('tone',k)['background']
        assert dict(bg,tiles=bg['initial'])==plan('patch',k)['background']
        assert sorted(bg['tiles'])==sorted(bg['initial'])
        assert sorted(bg['tiles'].count(i) for i in range(4))==[6,6,6,7]
        assert bg['sources']==sources[bg['name']]
        assert bg['after']<=bg['before']
        if p['group']=='swap':
            reverse=f"{p['index']^1:02d}-{k[-1]}"
            assert core(q)==core(plan('inlay',reverse))
            assert png('inlay',k)==png('inlay',reverse) and png('blind',k)==png('blind',reverse)
    fields=['subject','place','joint','setting_pair','caption_pair']
    for group in ['swap','coco','random','all']:
        take=[k for k in keys if group=='all' or prompt(k)['group']==group]
        res=stats['groups'][group]={}
        all_vals={}
        backgrounds=[plan('habitat',k)['background'] for k in take]
        res['context']=dict(before=float(np.mean([b['before'] for b in backgrounds])),
            after=float(np.mean([b['after'] for b in backgrounds])),
            fallback=sum(bool(b['fallback']) for b in backgrounds),
            changed=sum(png('patch',k)!=png('habitat',k) for k in take),
            families=len({b['name'] for b in backgrounds}))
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
        for m,b in [('habitat','blind'),('habitat','tone'),('habitat','patch'),('habitat','inlay'),('habitat','reference')]:
            res[m+'_minus_'+b]={k:summary(x-all_vals[b][k],group) for k,x in all_vals[m].items()}
        print(group,[res[m]['counts']['correct'] for m in METHODS])
    paired=stats['pairs']={}
    for m in METHODS:
        paired[m]={}
        for field in fields:
            y=np.asarray([scores[m,k][field] for k in keys[:96]]).reshape(24,2,2).all(1)
            paired[m][field]=dict(
                                   total=int(y.sum()),interval=summary(y.mean(1),'pairs'))
            if field=='joint':print(m,'both settings pass',int(y.sum()),'of 48')
    stats['comparisons']={}
    for other in ['inlay','blind','patch','reference']:
        for field in ['subject','place','joint','caption_pair']:
            def passes(m):return np.asarray([scores[m,k][field] for k in keys[:96]]).reshape(24,2,2).all(1).mean(1)
            stats['comparisons'][other+'_'+field]=summary(passes('habitat')-passes(other),'pairs')
    stats['time_ms']={}
    for m in ['reference','habitat']:
        if m=='habitat':t=get('export_ms')
        else:t=get('reference_ms')
        assert set(t)=={m+'/'+k+'.png' for k in keys}
        v=list(t.values())
        stats['time_ms'][m]=dict(mean=float(np.mean(v)),median_p95=np.percentile(v,[50,95]).tolist())
    stats['memory']=dict(habitat=max(r['rss'] for (m,k),r in traces.items() if m=='habitat'),
        reference=max(r['rss_kb'] for r in refs)*1024,cuda=max(r['peak_gpu'] for r in refs))
    stats['pixels']={m:{k:v for k,v in row.items() if k not in ['details','closest']} for m,row in get('pixels').items()}
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main()
