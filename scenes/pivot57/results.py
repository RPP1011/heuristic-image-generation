"""Compute prompt-paired estimates from measurement JSON without model weights."""
from report import read,interval
from pathlib import Path
import numpy as np,json
def analyze(group):
    ps=read('holdout' if group=='fresh' else group)
    n=len(ps)
    hashes=read(group+'_hashes')
    keys=[f'{i:02d}-{j}' for i in range(n) for j in range(2)]
    batch=read(group+'_scores')
    S={(v['method'],v['key']):v for v in batch}
    assert len(S)==len(batch)==len(hashes)*len(keys)
    boxes=read(group+'_presence')
    lookup=read(group+'_pivot')
    ref=[json.loads(v) for v in Path('reference.jsonl' if group=='fresh' else group+'.jsonl').read_text().splitlines()]
    assert len(ref)==len(keys)
    F=read('fresh_targets') if group=='fresh' else None
    selected=[k for k in keys if F is None or k[:2] in F]
    assert len(boxes)==len(hashes)*len(selected)
    groups=np.arange(len(keys))//2
    seen=np.array([int(k[:2]) for k in selected])
    output=dict(prompts=n,images=len(batch),cases=len(seen),active=sum(v['active'] for v in lookup.values()),
                actor_sources=len({r['layers'][0]['source'] for r in lookup.values() if r['active']}),
                geometry_sources=len({r['layers'][1]['geometry'] for r in lookup.values() if r['active']}),
                methods={},paired={})
    if group=='fresh':neighbors=read('neighbors')
    if group=='focus':
        assert all(a['seeds']==b['seeds'] and a['props']==b['props'] for a,b in zip(ps[::2],ps[1::2]))
        labels=sorted({r['props'][0] for r in ps})
        cats=np.repeat([labels.index(r['props'][0]) for r in ps[::2]],2)
    data={}
    for m,h in hashes.items():
        assert sorted(h)==keys
        scores=[S[m,k] for k in keys]
        present=[boxes[m+'/'+k] for k in selected]
        for k,v in zip(selected,present):
            expected=set(F[k[:2]]['wanted'].values()) if F is not None else {'person',*ps[int(k[:2])]['props']}
            assert set(v)==expected
        instances=np.array([int(k[:2]) for k,v in zip(selected,present) for _ in v])
        a=data[m]=dict(hit=np.array([v['rank']==1 for v in scores],float),align=np.array([v['align'] for v in scores]),
            aesthetic=np.array([v['aesthetic'] for v in scores]),
            seed=np.repeat([v['seed_distance'] for v in scores[::2]],2),
            all_classes=np.array([min(v.values())>=.5 for v in present],float),
            detected=np.array([x>=.5 for v in present for x in v.values()],float))
        if m=='reference':
            t=np.array([r['seconds']*1000 for r in ref]);rss=max(r['rss_kb']*1024 for r in ref);gpu=max(r['peak_gpu'] for r in ref)
        else:
            q=read(group+'_'+m)
            assert all(q[k]['sha']==h[k][0] and q[k]['seed']==ps[int(k[:2])]['seeds'][int(k[-1])] for k in keys)
            t=np.array([q[k]['ms'] for k in keys]);rss=max(q[k]['rss'] for k in keys);gpu=0
        row=output['methods'][m]=dict(hits=int(a['hit'].sum()),align=float(a['align'].mean()),
            aesthetic=float(a['aesthetic'].mean()),seed=float(a['seed'].mean()),all_classes=int(a['all_classes'].sum()),
            detected=int(a['detected'].sum()),targets=len(instances),
            unique=len({v[0] for v in h.values()}),ms=np.percentile(t,[50,95]).round(3).tolist(),rss=rss,gpu=gpu,
            multi=[sum(min(v.values())>=.5 for v in present if len(v)>1),sum(len(v)>1 for v in present)])
        if group!='fresh':
            row.update(people=sum(v['person']>=.5 for v in present),
                       props=sum(min(x for k,x in v.items() if k!='person')>=.5 for v in present))
        if group=='focus':
            margin=np.array([v['action_margin'] for v in scores]).reshape(-1,2,2)
            gap=margin.sum(axis=1).ravel()
            assignment=a['assignment']=np.where(gap>0,1.,np.where(gap==0,.5,0.))
            row.update(assignment=float(assignment.sum()),ties=int(np.sum(gap==0)),both=int((margin>0).all(axis=1).sum()),
                       per_class={label:float(assignment[cats==i].sum()) for i,label in enumerate(labels)})
        if group=='fresh':
            row.update(parti=int(a['hit'][:96].sum()),coco=int(a['hit'][96:].sum()),
                       nearest=np.percentile([neighbors[m+'/'+k]['max'] for k in keys],[50,95,100]).round(5).tolist())
            if m!='reference':
                row['same_as_straight']=sum(h[k]==hashes['straight'][k] for k in keys)
                if m in ['context','wash']:
                    row['nearest_background']=sum(neighbors[m+'/'+k]['nearest'] in q[k]['context']['images'] for k in keys)
                    row['inpaint']=float(np.mean([q[k]['context']['inpaint'] for k in keys]))
        print(group,m,row['hits'],row.get('assignment'),row['all_classes'],row['detected'],round(row['aesthetic'],3),row['ms'])
    for x,y in [('pivot','stencil'),('pivot','straight'),('pivot','apart'),('pivot','center'),
                ('center','stencil'),('pivot','reference'),('context','pivot'),('wash','pivot'),
                ('wash','context'),('wash','straight'),('wash','reference')]:
        if x not in data or y not in data:continue
        out=output['paired'][x+'_minus_'+y]={}
        for field,arr in data[x].items():
            d=arr-data[y][field]
            ix=instances if field=='detected' else seen if field=='all_classes' else groups
            if group=='focus':ix=cats if field=='assignment' else ix//2
            out[field]=interval(d,ix,group=='fresh' and field not in ['all_classes','detected'])
    return output

if __name__=='__main__':
    results={g:analyze(g) for g in ['focus','natural','fresh']}
    Path('results.json').write_text(json.dumps(results,indent=2)+'\n')
    print('VERIFIED')
