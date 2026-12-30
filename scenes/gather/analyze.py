"""Audit matched controls, paired counts, aggregate tests and costs."""
from build import packed
from prompts import manifest
import json,numpy as np
from pathlib import Path
METHODS=['habitat','grid','pooled','raw','gather','reference']
def get(name):return json.loads(Path(name+'.json').read_text())

def summary(x,group):
    x=np.asarray(x,float)
    rng=np.random.default_rng(954)
    def draw(a):
        return rng.choice(a,(10000,len(a))).mean(axis=1)
    def both(a):return draw(a.reshape(24,2).mean(1))
    def coco(a):return draw(a)
    if group=='all':v=(2*both(x[:48])+coco(x[48:72])+draw(x[72:]))/4
    elif group=='collective':v=coco(x)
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
    stats={'groups':{}}
    def members(q):
        return sorted(({k:v for k,v in o.items() if k not in ['xy','scale']} for o in q['objects']),key=lambda o:o.get('member',-1))
    for k,row in zip(keys,refs):
        p=prompt(k)
        assert p['index']==row['index'] and p['seeds'][int(k[-1])]==row['seed']
        q=plan('gather',k)
        for m in METHODS[:-1]:
            u=plan(m,k)
            assert traces[m,k]['seed']==row['seed']
            assert u['mode']==m and u['text']==p['text'] and q['background']==u['background']
            if m!='habitat':
                assert members(q)==members(u)
                assert ('cluster' in q)==('cluster' in u)
            if 'cluster' not in q:assert png('gather',k)==png(m,k)
        if 'cluster' in q:
            c=q['cluster']
            assert c['before']==plan('raw',k)['cluster']['points']
            assert sorted(o['member'] for o in q['objects'] if 'member' in o)==list(range(c['n']))
            assert all(0<v<1024 for o in q['objects'] if 'member' in o for v in o['xy'])
        if p['group']=='swap':
            assert q['cluster']['n']==p['count'] and q['cluster']['name']==p['subject']
            assert len(q['objects'])==p['count']
    fields=['subject','count','joint','number_pair','caption_pair']
    for group in ['swap','collective','random','all']:
        take=[k for k in keys if group=='all' or prompt(k)['group']==group]
        res=stats['groups'][group]={}
        all_vals={}
        clusters=[plan('gather',k).get('cluster') for k in take]
        res['operations']=dict(active=sum(bool(c) for c in clusters),
            conditional=sum(bool(c and c['pool']!='*') for c in clusters),
            separated=sum(png('raw',k)!=png('gather',k) for k in take),
            changed=sum(png('habitat',k)!=png('gather',k) for k in take))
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
        for m,b in [('gather',b) for b in METHODS if b!='gather']:
            res[m+'_minus_'+b]={k:summary(x-all_vals[b][k],group) for k,x in all_vals[m].items()}
        print(group,[res[m]['counts']['correct'] for m in METHODS])
    paired=stats['pairs']={}
    for m in METHODS:
        paired[m]={}
        for field in fields:
            y=np.asarray([scores[m,k][field] for k in keys[:96]]).reshape(24,2,2).all(1)
            paired[m][field]=dict(
                                   total=int(y.sum()),interval=summary(y.mean(1),'pairs'))
            if field=='joint':print(m,'subject and count pass on both images',int(y.sum()),'of 48')
    stats['comparisons']={}
    for other in ['habitat','grid','pooled','raw','reference']:
        for field in ['subject','count','joint','caption_pair']:
            def passes(m):return np.asarray([scores[m,k][field] for k in keys[:96]]).reshape(24,2,2).all(1).mean(1)
            stats['comparisons'][other+'_'+field]=summary(passes('gather')-passes(other),'pairs')
    stats['time_ms']={}
    for m in ['reference','gather']:
        if m=='gather':t=get('export_ms')
        else:t=get('reference_ms')
        assert set(t)=={m+'/'+k+'.png' for k in keys}
        v=list(t.values())
        stats['time_ms'][m]=dict(mean=float(np.mean(v)),median_p95=np.percentile(v,[50,95]).tolist())
    stats['memory']=dict(gather=max(r['rss'] for (m,k),r in traces.items() if m=='gather'),
        reference=max(r['rss_kb'] for r in refs)*1024,cuda=max(r['peak_gpu'] for r in refs))
    stats['pixels']={m:{k:v for k,v in row.items() if k not in ['details','closest']} for m,row in get('pixels').items()}
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main()
