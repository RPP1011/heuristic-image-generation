"""Summarize paired draws without counting two seeds as independent prompts."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from build import packed

METHODS=['vector','unconditioned','hard','seam','reference']
SETS={'setting':(0,32,16),'natural':(32,64,32),'open':(64,96,8)}
TARGETS=['bicycle','dog','bench','horse','person','bus','car','person','bowl','suitcase','laptop','chair','boat','person','bicycle','cat']
def read(name):return json.loads(Path(name+'.json').read_text())
def summary(a):
    x=np.array(a).astype(float)
    rng=np.random.default_rng(6237)
    boot=rng.choice(x,(10000,len(x))).mean(1)
    return [float(x.mean()),*np.percentile(boot,[2.5,97.5]).tolist()]

def main():
    prompts=read('prompts')
    with packed('archive') as a:
        traces=[json.loads(x) for x in a.extractfile('traces.jsonl')]
        scores=json.load(a.extractfile('scores.json'))
        detections=json.load(a.extractfile('detections.json'))
        hashes={k.removesuffix('.png'):h for h,k in (l.decode().split() for l in a.extractfile('hashes.txt'))}
    assert len(hashes)==len(scores)==len(detections)==960 and len(traces)==768
    data={(r['method'],r['key']):r for r in scores}
    trace={(r['method'],r['key']):r['program'] for r in traces}
    with packed('checkpoint') as a:bands=json.load(a.extractfile('bands.json'))
    ids={b['id'] for level in bands['levels'] for b in level}
    assert len(ids)==sum(map(len,bands['levels']))
    assert all(x['license'] in [4,5] for x in bands['credits'].values())
    assert not ids.intersection(p.get('image') for p in prompts)
    with packed('../structure/checkpoint') as a:
        anchors={x['image'] for group in json.load(a.extractfile('atlas_parts.json')).values() for x in group}
        foreground={x['image_id'] for x in json.load(a.extractfile('source_info.json')).values()}
    with packed('../views/checkpoint') as a:
        foreground.update(x['image_id'] for x in json.load(a.extractfile('credits.json')).values())
    assert not ids & foreground
    out=dict(sources=len(ids),overlap_anchors=sorted(ids&anchors))
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    paths=[]
    def path(m,k):return [b['id'] for b in trace[m,k]['scenery']['path']]
    shares=[]
    for k in keys:
        a=trace['vector',k]
        for m in METHODS[1:4]:
            b=trace[m,k]
            assert {q:v for q,v in a.items() if q!='scenery'}=={q:v for q,v in b.items() if q!='scenery'},(k,m)
        assert path('hard',k)==path('seam',k)
        paths.append(tuple(path('seam',k)))
        assert len(set(paths[-1]))==3 and ids.issuperset(paths[-1])
        y,z=[s['boundary'] for s in trace['seam',k]['scenery']['seams']]
        shares.extend([y/1024,(z-y)/1024,1-z/1024])
    uses=Counter(x for path_ids in paths for x in path_ids)
    out.update(unique_paths=len(set(paths)),used=len(uses),max_uses=max(uses.values()),largest_region=max(shares),
               same_program=len(keys),empty_foreground=[sum(not trace['seam',k]['objects'] for k in keys[2*l:2*h])
                                                      for l,h,n in SETS.values()])
    out['boundary']={m:np.mean([s['rgbDifference'] for k in keys for s in trace[m,k]['scenery']['seams']]) for m in ['hard','seam']}
    out['timing']={}
    for m,f in [('reference','reference_ms'),('seam','export_ms')]:
        if not Path(f+'.json').exists():continue
        times=read(f)
        assert len(times)==192 and all(k.removesuffix('.png') in hashes for k in times)
        out['timing'][m]=dict(p50_p95=np.percentile(list(times.values()),[50,95]).tolist(),mean=np.mean(list(times.values())))
    def metric(m,k,name):
        r=data[m,k]
        if name=='top1':return float(r['rank']==1)
        if name=='subject':return float(detections[m+'/'+k].get(TARGETS[int(k[:2])//2],[0])[0]>=.5)
        if name=='right':return float(r['margin']>0)
        if name in ('both','assigned'):
            other=data[m,f'{int(k[:2])^1:02d}-{k[-1]}']
            return float(min(r['margin'],other['margin'])>0 if name=='both' else r['margin']+other['margin']>0)
        return r[name]
    for name,(l,h,n) in SETS.items():
        stats={}
        take=keys[2*l:2*h]
        for m in METHODS:
            stats[m]={'unique':len({hashes[m+'/'+k] for k in take}),
                      'unchanged':sum(hashes[m+'/'+k]==hashes['vector/'+k] for k in take)}
        features=['align','top1','aesthetic','seed_distance']
        if name=='setting':features+=['right','margin','assigned','both','subject']
        for field in features:
            values={}
            for m in METHODS:
                v=[metric(m,k,field) for k in take if field!='seed_distance' or k.endswith('0')]
                values[m]=np.array(v).reshape(n,-1).mean(1)
                stats[m][field]=np.mean(v)
            for m in METHODS:
                if m=='seam':continue
                stats.setdefault('vs_'+m,{})[field]=summary(values['seam']-values[m])
        out[name]=stats
    out['open_families']={prompts[i]['group']:{m:sum(data[m,k]['rank']==1 for k in keys[2*i:2*i+8]) for m in METHODS} for i in range(64,96,4)}
    out['pair_path_changes']={m:sum(path(m,k)!=path(m,keys[ii+2]) for ii,k in enumerate(keys[:64]) if ii%4<2) for m in METHODS[1:4]}
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')
    print('All checks passed')
    for s in SETS:
        for m in METHODS:print(s,m,out[s][m])
if __name__=='__main__':main()
