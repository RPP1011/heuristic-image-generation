"""Recompute diagnostics and clustered paired intervals from published evidence."""
import json
from pathlib import Path
import numpy as np
from build import packed,read
from prompts import manifest,ROLES

METHODS=['prior','body','loose','fixed','contact','reference']
def get(name):return json.loads(Path(name+'.json').read_text())
def summary(x,group):
    a=np.asarray(x,float)
    rng=np.random.default_rng(610237)
    def boot(v):return rng.choice(v,(10000,len(v))).mean(1)
    if group in ('single','binding'):sample=boot(a.reshape(-1,2).mean(1))
    elif group=='all':
        sample=(2*boot(a[:48].reshape(-1,2).mean(1))+boot(a[48:72].reshape(-1,2).mean(1))+boot(a[72:]))/4
    else:sample=boot(a)
    return [float(a.mean()),*map(float,np.percentile(sample,[2.5,97.5]))]

def main():
    prompts=get('prompts')
    assert prompts==manifest()
    from fit import learn
    assert get('parts')==learn({**read('base')['programs'],**read('extra')})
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
        p=prompts[int(k[:2])]
        if p['group']=='open':
            assert all(png(m,k)==png('prior',k) for m in METHODS[1:-1])
            continue
        for m in ['fixed','loose','contact']:
            obj=objects(m,k)
            assert plan(m,k)['applied'] and obj[0]['name']==('couch' if p['host']=='sofa' else p['host'])
            assert [r['role'] for r in plan(m,k)['request']]==p['roles']
            assert all(o['name']!=obj[0]['name'] for o in obj[1:])
            assert [(o['ops'],o['ink']) for o in obj]==[(o['ops'],o['ink']) for o in objects('contact',k)]
            assert obj[0]['ops']==objects('body',k)[0]['ops']
            if 'colors' in p:
                assert all(o['color']==p['colors'][o['part']] for o in obj[1:])
                other=f"{int(k[:2])^1:02d}-{k[-1]}"
                def geom(q):return [(o['ops'],o['scale'],o['xy']) for o in objects(m,q)]
                assert geom(k)==geom(other) and png(m,k)!=png(m,other)
    stats={'groups':{}}
    for group in ['single','binding','open','all']:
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
            if group in ['single','binding']:
                z.update(noun=[r['noun_rank']==1 for r in s])
                z['parts']=[set(p['roles'])==set(r['roles'][:len(p['roles'])])
                            for r in s for p in [prompts[int(r['key'][:2])]]]
                z['joint']=[a and b for a,b in zip(z['noun'],z['parts'])]
                z['margin']=[float(r['margin']>0)+.5*(r['margin']==0) for r in s]
            v=values[m]={k:np.array(u,dtype=float).reshape(-1,2).mean(1) for k,u in z.items()}
            row=g[m]={k:float(a.mean()) for k,a in v.items()}
            row.update(n=len(s),correct=sum(z['top1']),nonempty_correct=sum(z['nonempty_top1']),unique=len(set(png(m,k) for k in take)),
              empty=None if m=='reference' else sum(not objects(m,k) for k in take))
            if 'noun' in z:
                row.update(named=sum(z['noun']),parts_correct=sum(z['parts']),joint_correct=sum(z['joint']))
                row['both_captions']=int((np.array(z['margin']).reshape(-1,2,2)==1).all(1).sum())
                row['pairs_changed']=sum(png(m,k)!=png(m,f'{int(k[:2])+1:02d}-{k[-1]}') for k in take if int(k[:2])%2==0)
        for m,b in [('contact',x) for x in METHODS if x!='contact']:
            g[m+'_minus_'+b]={f:summary(v-values[b][f],group) for f,v in values[m].items()}
        print(group,[g[m]['correct'] for m in METHODS])
    stats['contact']=get('geometry')
    stats['pixel_swap']={}
    for m,v in get('binding').items():
        assert len(v['rows'])==v['n']==16
        for r in v['rows']:
            assert r['active']==(min(r['top']['pixels'],r['bottom']['pixels'])>=1049)
            assert r['passed']==(r['active'] and r['bottom']['y']-r['top']['y']>51.2)
        stats['pixel_swap'][m]={k:v[k] for k in ['passed','active','n']}
    stats['by_role']={}
    for role in ROLES:
        take=[k for k in keys if prompts[int(k[:2])].get('roles')==[role]]
        assert len(take)==16
        stats['by_role'][role]={m:sum(scores[m,k]['roles'][0]==role for k in take) for m in METHODS}
    stats['memory']=dict(contact=max(r['rss'] for (m,k),r in rows.items() if m=='contact'),
        reference=max(r['rss_kb'] for r in refs)*1024,cuda=max(r['peak_gpu'] for r in refs))
    stats['time_ms']={}
    for m,file in [('contact','export_ms'),('reference','reference_ms')]:
        if Path(file+'.json').exists():
            t=get(file)
            assert set(t)=={m+'/'+k+'.png' for k in keys}
            stats['time_ms'][m]=dict(mean=float(np.mean(list(t.values()))),median_p95=np.percentile(list(t.values()),[50,95]).tolist())
    if Path('neighbors.json').exists():
        rows2=get('neighbors')
        stats['reuse']={}
        for m in ['contact','body']:
            r=[v for v in rows2 if v['method']==m]
            assert len(r)==144
            same=sum(v['nearest']==[v['name'],v['anchor']] for v in r)
            stats['reuse'][m]=dict(images=len(r),anchor_nearest=same,
                nearest=np.percentile([v['cosine'] for v in r],[50,95,100]).tolist())
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main()
