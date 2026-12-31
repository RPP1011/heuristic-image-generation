"""Post-hoc Phase trial. All masks and all prompts match the original comparisons."""
from report import interval,read
from plan import save,sha
from pair import feature,box,score
from pathlib import Path
import numpy as np,sys

def timing():
    from phase import Phase
    from stream import encode
    import time,tempfile,resource
    e=Phase()
    def get(q):return encode(e.render(e.plan(q['text'],q['seeds'][0])))
    ps=read('holdout');rows=read('phase_fresh')
    get(ps[-1]);times={}
    with tempfile.TemporaryDirectory(dir='.') as d:
        for q in ps[::4]:
            k=f"{q['index']:02d}-0"
            start=time.perf_counter()
            b=get(q);Path(d,k+'.png').write_bytes(b)
            times[k]=round(1000*(time.perf_counter()-start),3)
            assert sha(b)==rows[k]['sha']
    save('latency_phase',dict(ms=times,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
def group(g):
    natural=g=='natural'
    ps=read('natural' if natural else 'holdout')
    h=read('phase_'+g);rows=read(g+'_weave')
    keys=sorted(h)
    assert keys==sorted(rows)
    data=read('phase_'+g+'_scores')+read(g+'_scores')
    scores={(r['method'],r['key']):r for r in data}
    boxes={**read('phase_'+g+'_boxes'),**read(g+'_boxes')}
    subset=[k for k in keys if 'phase/'+k in boxes]
    assert len(subset)==(96 if natural else len(read('fresh_targets'))*2)
    mm={};stats={}
    for m in ('phase','anchor','weave','joint','reference'):
        u=mm[m]={}
        v=[scores[m,k] for k in keys]
        u['hits']=np.array([int(r['rank']==1) for r in v])
        u['alignment']=np.array([r['align'] for r in v])
        u['aesthetic']=np.array([r['aesthetic'] for r in v])
        u['diversity']=np.repeat([r['seed_distance'] for r in v[::2]],2)
        u['detected']=np.array([int(all(z[0]>=.5 for z in boxes[m+'/'+k].values())) for k in subset])
        if natural:
            def matches(k):
                p=ps[int(k[:2])]
                t=feature(*map(box,p['boxes']))
                det=[boxes[m+'/'+k][w] for w in p['pair']]
                if min(r[0] for r in det)<.5:return 0
                return int(score(feature(*(box(b,True) for _,b in det)),t)['close'])
            u['close']=np.array(list(map(matches,keys)))
        stats[m]={f:int(x.sum()) if x.dtype.kind=='i' else round(float(x.mean()),5) for f,x in u.items()}
    paired={}
    for m,u in mm.items():
        if m=='phase':continue
        out=paired['phase_minus_'+m]={}
        for f,d in u.items():
            ids=subset if f=='detected' else keys
            out[f]=interval(mm['phase'][f]-d,np.array([int(k[:2]) for k in ids]),
                            f!='detected' or natural,cut=24 if natural else 48)
    return dict(methods=stats,paired=paired,unique=len({r['sha'] for r in h.values()}))
def report():
    values={g:group(g) for g in ('natural','fresh')}
    objects=read('objects_scored')['rows']
    ks={g:read('phase_'+g) for g in values}
    nearest=[ks[o['group']][o['key']]['nearest'][o['layer']] for o in objects]
    similarity=np.array([v[1] for v in nearest])
    groups=np.array([int(o['key'][:2])+(96 if o['group']=='natural' else 0) for o in objects])
    values['source']=dict(n=len(objects),top=sum(v[0] in o['ids'] for v,o in zip(nearest,objects)),
          first=sum(v[0]==o['ids'][0] for v,o in zip(nearest,objects)),
          similarity=np.percentile(similarity,[10,50,90]).round(5).tolist(),
          gaps={m:interval(similarity-[o['scores'][m]['similarity'] for o in objects],groups,True,96)
                for m in ('anchor','joint','weave')})
    measured=read('latency_phase')
    ts=list(measured['ms'].values());assert len(ts)==24
    values['timing']=dict(median_p95=np.percentile(ts,[50,95]).round(3).tolist(),rss=measured['rss'],
                          usd_1000=round(np.mean(ts)*.25/3600,5))
    save('follow',values)
    print('FOLLOW',values['fresh']['methods']['phase'],values['source'])
if __name__=='__main__':
    if '--time' in sys.argv:timing()
    else:report()
