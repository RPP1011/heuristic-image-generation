"""Recompute intervention and transfer statistics from archived measurements."""
import json
from collections import Counter
import numpy as np
from pathlib import Path
from report import interval,read
def save(name,out):
    Path(name+'.json').write_text(json.dumps(out,indent=2)+'\n')
def sources(name):
    traces=read(name+'_trace')['tandem']
    active={k:r for k,r in traces.items() if r['active']}
    ids=Counter((r['actors'][0],r['photos'][0]) for r in active.values())
    return dict(images=len(active),prompts=len(set(k[:2] for k in active)),
        poses=len({r['poses'][0] for r in active.values()}),
        layouts=len({r['source'] for r in active.values()}),
        actor_sources=len({a for a,b in ids}),prop_sources=len({b for a,b in ids}),pairs=len(ids),
        max_repeats=max(ids.values(),default=0))
def intervention():
    prompts=read('focus')
    old=read('exclude')
    assert len(prompts)==len({r['text'].lower() for r in prompts})==96
    hashes=read('focus_hashes')
    keys=sorted(hashes['tailor'])
    scores={(s['method'],s['key']):s for s in read('focus_scores')}
    masks=read('proximity')
    boxes=read('focus_boxes')
    traces=read('focus_trace')
    assert len(scores)==len(masks)==len(boxes)==768
    for i in range(0,96,2):
        a,b=prompts[i:i+2]
        assert a['seeds']==b['seeds'] and a['props']==b['props']
        assert a['group']!='standing beside' and b['group']=='standing beside'
        assert a['text'].lower() not in old['text'] and b['text'].lower() not in old['text']
    for k in keys:
        u,v=(traces[m][k] for m in ['tandem','apart'])
        if u['active']:
            assert all(u[t]==v[t] for t in ['actors','photos','poses','unit','sign','slot','source'])
            assert not set(u['actors'])&set(u['photos'])
            assert not {u['source'],*u['poses']}&set(u['actors']+u['photos'])
        else:assert hashes['tandem'][k]==hashes['tailor'][k]
        if int(k[:2])%2:assert hashes['tandem'][k]==hashes['apart'][k]
    methods=['tailor','apart','tandem','reference']
    arrays={}
    out={'sources':sources('focus'),'broad_sources':sources('fresh')}
    # Order is (scenario, seed, action/standing). Keep paired seeds together in resampling.
    order=[f'{2*i+a:02d}-{s}' for i in range(48) for s in [0,1] for a in [0,1]]
    groups=np.repeat(np.arange(8),12)
    names=[p['props'][0] for p in prompts[::12]]
    assert len(set(names))==8
    for m in methods:
        V=[]
        for k in order:
            r=scores[m,k];person=boxes[m+'/'+k]['person'][0]>=.5
            prop=boxes[m+'/'+k][prompts[int(k[:2])]['props'][0]][0]>=.5
            distance=masks[m+'/'+k]['distance']
            V.append([r['action_margin'],person,prop,person and prop,r['rank']==1,r['align'],r['aesthetic'],
                      scores[m,k[:-1]+'0']['seed_distance'],distance if distance is not None else -1])
        a=np.array(V,float).reshape(96,2,-1)
        margin=a[:,:,0];gap=a[:,:,8]
        def win(x):return (x>0)+.5*(x==0)
        def proximity(t):
            return np.column_stack([(gap[:,0]>=0)&(gap[:,0]<=t),gap[:,1]>t])
        visible=(gap>=0)
        proxy=proximity(.03)
        v=arrays[m]=dict(assignment=win(margin.sum(1)),binary=win(margin).mean(1),
            both_binary=(margin>0).all(1).astype(float),presence=a[:,:,3].mean(1),
            mask_both=proxy.all(1).astype(float),action_close=proxy[:,0].astype(float),
            side_apart=proxy[:,1].astype(float),visible=visible.mean(1),
            caption=a[:,:,4].mean(1),cosine=a[:,:,5].mean(1),aesthetic=a[:,:,6].mean(1),
            diversity=a[:,:,7].mean(1),margin=margin.mean(1))
        out[m]=dict(means={n:float(x.mean()) for n,x in v.items()},person=int(a[:,:,1].sum()),
            prop=int(a[:,:,2].sum()),both=int(a[:,:,3].sum()),both_by_role=a[:,:,3].sum(0).astype(int).tolist(),
            caption=int(a[:,:,4].sum()),exact_ties=int(sum(margin.sum(1)==0)),visible=visible.sum(0).astype(int).tolist(),
            close_near=[int(((gap[:,1]>=0)&(gap[:,1]<=t)).sum()) for t in [.01,.03,.08]],
            pass_by_threshold=[proximity(t).sum(0).tolist() for t in [.01,.03,.08]],
            unique=len({r[0] for r in hashes[m].values()}),
            per_class={label:{key:float(v[key][groups==j].mean()) for key in ['assignment','presence','mask_both','caption']} for j,label in enumerate(names)})
    for m in ['tailor','apart','reference']:
        out['tandem_minus_'+m]={n:interval(v-arrays[m][n],groups) for n,v in arrays['tandem'].items()}
    save('analysis',out)
def natural():
    rows=read('natural')
    used=read('exclude')
    assert len(rows)==len({p['image'] for p in rows})==len({p['text'].lower() for p in rows})==48
    assert not set(p['image'] for p in rows)&(set(used['image'])|{r.get('image') for r in read('holdout')})
    assert not set(p['text'].lower() for p in rows)&(set(used['text'])|{r['text'].lower() for r in read('focus')+read('holdout')})
    scores={(s['method'],s['key']):s for s in read('natural_scores')}
    hashes=read('natural_hashes')
    assert len(scores)==288
    keys=sorted(hashes['tailor'])
    boxes=read('natural_boxes')
    active=np.array([hashes['tandem'][k][1]>0 for k in keys])
    assert all(active[::2]==active[1::2])
    assert all(hashes['tailor'][k]==hashes['tandem'][k] for k,x in zip(keys,active) if not x)
    out={'sources':sources('natural'),'changed':sum(hashes['tailor'][k]!=hashes['tandem'][k] for k in keys)}
    X={}
    for m in hashes:
        z=[]
        for k in keys:
            s=scores[m,k];b=boxes[m+'/'+k]
            props=rows[int(k[:2])]['props']
            assert set(b)==set(['person']+props)
            z.append([b['person'][0]>=.5,all(b[v][0]>=.5 for v in props),all(v[0]>=.5 for v in b.values()),s['rank']==1,
                      s['align'],s['aesthetic'],scores[m,k[:-1]+'0']['seed_distance']])
        a=X[m]=np.array(z,float)
        out[m]=dict(person=int(a[:,0].sum()),props=int(a[:,1].sum()),both=int(a[:,2].sum()),caption=int(a[:,3].sum()),
            active_both=int(a[active,2].sum()),active_caption=int(a[active,3].sum()),align=float(a[:,4].mean()),
            aesthetic=float(a[:,5].mean()),seed_distance=float(a[:,6].mean()))
    for m in ['tailor','reference']:
        out['tandem_minus_'+m]={n:interval(x,np.arange(len(x))//2) for n,x in zip(['person','props','both','caption','align','aesthetic','diversity'],(X['tandem']-X[m]).T)}
    save('transfer',out)
if __name__=='__main__':
    intervention()
    if Path('natural_boxes.json').exists():natural()
