"""Recompute checks, matched effects and score summaries from the archive."""
from pathlib import Path
import json,numpy as np
from build import packed
from prompts import manifest,ROLES
METHODS=['contact','hollow','structure','light','clay','reference']
def get(name):return json.loads(Path(name+'.json').read_text())

def summary(x,group):
    x=np.asarray(x,float)
    rng=np.random.default_rng(88117)
    def draw(a):return rng.choice(a,(10000,len(a))).mean(axis=1)
    def block(a):return draw(a.reshape(-1,2).mean(1))
    if group in ['single','binding']:v=block(x)
    elif group in ['all','old']:
        v=2*block(x[:48])+block(x[48:72])+draw(x[72:96])
        if group=='all':v=(v+draw(x[96:120])+draw(x[120:]))/6
        else:v/=4
    elif group=='new':v=(draw(x[:24])+draw(x[24:]))/2
    else:v=draw(x)
    return [float(x.mean()),*map(float,np.percentile(v,[2.5,97.5]))]

def main():
    ps=get('prompts')
    assert ps==manifest()
    with packed('archive') as a:
        traces={(r['method'],r['key']):r for r in map(json.loads,a.extractfile('traces.jsonl'))}
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        refs=list(map(json.loads,a.extractfile('reference_run.jsonl')))
    keys=[f"{i:02d}-{s}" for i in range(144) for s in (0,1)]
    assert len(scores)==len(hashes)==1728 and len(traces)==1440 and len(refs)==288
    def plan(m,k):return traces[m,k]['program']
    def png(m,k):return hashes[m+'/'+k+'.png']
    def prompt(k):return ps[int(k[:-2])]
    for k in keys:
        p=prompt(k)
        for m in METHODS[:-1]:
            q=plan(m,k)
            assert traces[m,k]['seed']==p['seeds'][int(k[-1])]
            assert q['mode']==m and q['text']==p['text']
            assert [(o['name'],o['ops'],o['ink']) for o in q['objects']]==[
                (o['name'],o['ops'],o['ink']) for o in plan('contact',k)['objects']]
        if 'roles' in p:
            assert [r['role'] for r in plan('clay',k)['request']]==p['roles']
        if 'handle' not in p.get('roles',[]):
            assert png('contact',k)==png('hollow',k)
        if not set(p.get('roles',[])) & {'handle','wings','wheels','dial'}:
            assert png('structure',k)==png('contact',k)
            assert png('light',k)==png('clay',k)
    stats={'groups':{}}
    for group in ['single','binding','open','new_parts','new_open','old','new','all']:
        take=[k for k in keys if group in ('all',prompt(k)['group'],'old' if int(k[:-2])<96 else 'new')]
        res=stats['groups'][group]={}
        all_vals={}
        for m in METHODS:
            s=[scores[m,k] for k in take]
            v=dict(correct=[r['rank']==1 for r in s],split_correct=[r['split_rank']==1 for r in s],
              align=[r['align'] for r in s],aesthetic=[r['aesthetic'] for r in s],
              diversity=[scores[m,k[:-1]+'0']['seed_distance'] for k in take])
            if all('noun_rank' in r for r in s):
                v['noun']=[r['noun_rank']==1 for r in s]
                v['parts']=[set(p['roles'])==set(r['roles'][:len(p['roles'])])
                            for r in s for p in [prompt(r['key'])]]
                v['both']=[a and b for a,b in zip(v['noun'],v['parts'])]
            vals=all_vals[m]={k:np.array(u,dtype=float).reshape(-1,2).mean(1) for k,u in v.items()}
            row=res[m]={k:float(a.mean()) for k,a in vals.items()}
            row.update(n=len(s),unique=len(set(png(m,k) for k in take)),
                       empty=None if m=='reference' else sum(not plan(m,k)['objects'] for k in take),
                       counts={k:int(sum(v[k])) for k in v if k in ('correct','split_correct','noun','parts','both')})
        for m,b in [('hollow','contact'),('structure','hollow'),('structure','contact'),('light','contact'),('clay','structure'),
                    ('clay','light'),('clay','contact'),('clay','reference')]:
            res[m+'_minus_'+b]={k:summary(x-all_vals[b][k],group) for k,x in all_vals[m].items()}
        print(group,[res[m]['counts']['correct'] for m in METHODS])
    stats['parts']={}
    for role in ROLES:
        item=stats['parts'][role]={}
        for m in METHODS:
            item[m]=[]
            for group in ['single','new_parts']:
                ks=[k for k in keys if prompt(k)['group']==group and prompt(k)['roles']==[role]]
                item[m].append(sum(scores[m,k]['roles'][0]==role for k in ks))
    stats['substitutions']={p['host']:o['name'] for p in ps if p['group']=='new_parts'
        for o in [plan('clay',f"{p['index']:02d}-0")['objects'][0]] if p['host']!=o['name']}
    stats['time_ms']={}
    for m in ['reference','clay']:
        if m=='clay':t=get('export_ms')
        else:t=get('reference_ms')
        assert set(t)=={m+'/'+k+'.png' for k in keys}
        v=list(t.values())
        stats['time_ms'][m]=dict(mean=float(np.mean(v)),median_p95=np.percentile(v,[50,95]).tolist())
    stats['memory']=dict(clay=max(r['rss'] for (m,k),r in traces.items() if m=='clay'),
        reference=max(r['rss_kb'] for r in refs)*1024,cuda=max(r['peak_gpu'] for r in refs))
    stats['pixels']={m:{k:v for k,v in row.items() if k not in ['details','closest']} for m,row in get('pixels').items()}
    stats['swaps']={m:row['passed'] for m,row in get('binding').items()}
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main()
