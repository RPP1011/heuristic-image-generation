"""Recompute checks, matched effects and score summaries from the archive."""
from pathlib import Path
import json,numpy as np
from build import packed
from prompts import manifest,TARGETS
METHODS=['posed','boxes','snap','cut','native','reference']
def get(name):return json.loads(Path(name+'.json').read_text())

def summary(x,group):
    x=np.asarray(x,float)
    rng=np.random.default_rng(88117)
    def draw(a):return rng.choice(a,(10000,len(a))).mean(axis=1)
    # Keep seeds together and preserve target category balance.
    if group in ('interaction','all'):
        v=sum(draw(x[i:i+8]) for i in range(0,48,8))
        v=(v+3*draw(x[48:72])+3*draw(x[72:]))/12 if group=='all' else v/6
    else:v=draw(x)
    return [float(x.mean()),*map(float,np.percentile(v,[2.5,97.5]))]

def main():
    ps=manifest()
    train={r['id'] for r in json.loads(Path('../clay/poses.json').read_text())}
    assert len({p['image'] for p in ps})==96 and not train.intersection(p['image'] for p in ps)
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
    geometry={(r['method'],r['key']):r for r in get('geometry')}
    pairs=[]
    for k in keys:
        p=prompt(k)
        for m in METHODS[:-1]:
            q=plan(m,k)
            assert traces[m,k]['seed']==p['seeds'][int(k[-1])]
            assert q['mode']==m and q['text']==p['text']
        q=plan('cut',k)
        if not q.get('selection',{}).get('rule'):
            assert all(png(m,k)==png('posed',k) for m in METHODS[1:-1])
            continue
        pair=q['selection']
        assert pair['person']!=pair['donor'] and pair['person'] in train and pair['donor'] in train
        assert plan('native',k)['selection']['donor']==pair['person']
        for m in ['boxes','snap','native']:
            assert plan(m,k)['objects'][1]['joints']==q['objects'][1]['joints']
        assert plan('boxes',k)['objects'][0]['shapes']==q['objects'][0]['shapes']
        assert plan('snap',k)['objects'][0]==q['objects'][0]
        assert plan('snap',k)['objects'][1]==plan('boxes',k)['objects'][1]
        pairs.append((pair['person'],pair['donor'],pair['name']))
    stats={'groups':{},'reuse':dict(composed=len(pairs),unique_pairs=len(set(pairs)),
          actors=len({r[0] for r in pairs}),donors=len({r[1] for r in pairs}))}
    for group in ['interaction','people','random','all']:
        take=[k for k in keys if group=='all' or prompt(k)['group']==group]
        res=stats['groups'][group]={}
        all_vals={}
        for m in METHODS:
            s=[scores[m,k] for k in take]
            v=dict(correct=[r['rank']==1 for r in s],
              align=[r['align'] for r in s],aesthetic=[r['aesthetic'] for r in s],
              diversity=[scores[m,k[:-1]+'0']['seed_distance'] for k in take])
            if group=='interaction':
                v['noun']=[r['noun_rank']==1 for r in s]
                if m!='reference':
                    for field in ['found','passed','all_contacts']:
                        v[field]=[geometry[m,k][field] for k in take]
                    v['joint_and_noun']=[a and b for a,b in zip(v['noun'],v['passed'])]
            vals=all_vals[m]={k:np.array(u,dtype=float).reshape(-1,2).mean(1) for k,u in v.items()}
            row=res[m]={k:float(a.mean()) for k,a in vals.items()}
            row.update(n=len(s),unique=len(set(png(m,k) for k in take)),
                       empty=None if m=='reference' else sum(not plan(m,k)['objects'] for k in take),
                       counts={k:int(sum(v[k])) for k in v if k in ('correct','noun','found','passed','all_contacts','joint_and_noun')})
        for m,b in [('boxes','posed'),('snap','boxes'),('cut','snap'),('native','cut'),('cut','posed'),('cut','reference')]:
            res[m+'_minus_'+b]={k:summary(x-all_vals[b][k],group) for k,x in all_vals[m].items() if k in all_vals[b]}
        print(group,[res[m]['counts']['correct'] for m in METHODS])
    stats['categories']={}
    for name in TARGETS:
        item=stats['categories'][name]={}
        subset=[k for k in keys if prompt(k)['target']==name]
        for m in METHODS:
            v=item[m]=dict(noun=sum(scores[m,k]['noun_rank']==1 for k in subset),
                caption=sum(scores[m,k]['rank']==1 for k in subset))
            if m!='reference':
                v.update({field:sum(geometry[m,k][field] for k in subset) for field in ['found','passed','all_contacts']})
    stats['time_ms']={}
    for m in ['reference','cut']:
        if m=='cut':t=get('export_ms')
        else:t=get('reference_ms')
        assert set(t)=={m+'/'+k+'.png' for k in keys}
        v=list(t.values())
        stats['time_ms'][m]=dict(mean=float(np.mean(v)),median_p95=np.percentile(v,[50,95]).tolist())
    stats['memory']=dict(cut=max(r['rss'] for (m,k),r in traces.items() if m=='cut'),
        reference=max(r['rss_kb'] for r in refs)*1024,cuda=max(r['peak_gpu'] for r in refs))
    stats['pixels']={m:{k:v for k,v in row.items() if k not in ['details','closest']} for m,row in get('pixels').items()}
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main()
