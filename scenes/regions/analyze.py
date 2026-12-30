"""Offline audit. Use a caption as the unit, keeping its two seeds together."""
from pathlib import Path
import json
import numpy as np
from build import packed

def read(f):return json.loads(Path(f+'.json').read_text())
def summary(values):
    x=np.array(values,dtype=float)
    res=np.random.default_rng(88103).choice(x,(10000,len(x))).mean(1)
    return [float(x.mean()),*np.percentile(res,[2.5,97.5]).tolist()]

def main():
    prompts=read('prompts')
    methods=['contact','grid','regions','detail','remix','source','reference']
    with packed('archive') as a:
        plans={(r['method'],r['key']):r for r in map(json.loads,a.extractfile('traces.jsonl'))}
        det=json.load(a.extractfile('detections.json'))
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        hashes={f.removesuffix('.png'):h for h,f in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        reference=list(map(json.loads,a.extractfile('reference_run.jsonl')))
    assert len(plans)==1152 and len(det)==len(scores)==len(hashes)==1344 and len(reference)==192
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    labels={k:prompts[int(k[:2])]['group'] for k in keys}
    groups=list(dict.fromkeys(labels.values()))
    def program(m,k):return plans[m,k]['program']
    def signature(m,k):
        p=program(m,k)
        return (p['links'],p['setting'],[(o['name'],o['box'],o['depth'],o.get('pose')) for o in p['objects']])
    gallery=set(read('gallery'))
    assert len({p['image'] for p in prompts if 'image' in p})==80
    assert not gallery.intersection(p.get('image') for p in prompts)
    for k in keys:
        for m in methods[1:-1]:
            assert signature(m,k)==signature('contact',k),(m,k)
            if not program(m,k)['paintProgram']['selected']:
                assert hashes[m+'/'+k]==hashes['contact/'+k]
    out={'matched_layouts':len(keys),'gallery':len(gallery),'groups':{}}
    def detection(m,k):
        return det[m+'/'+k].get(labels[k],[0])[0]
    def metrics(m,k):
        r=scores[m,k]
        return [float(detection(m,k)>=.5),float(r['rank']==1),r['align'],r['aesthetic'],scores[m,k[:-1]+'0']['seed_distance']]
    fields=['detection','retrieval','align','aesthetic','seed_distance']
    for group in [*groups,'parts','patterns','objects','all']:
        take=[k for k in keys if group=='all' or group==labels[k] or (group=='objects' and int(k[:2])<64) or (group=='parts' and int(k[:2])<32) or (group=='patterns' and 32<=int(k[:2])<64)]
        g=out['groups'][group]={'draws':len(take)}
        target=group not in ('all','random','open')
        if target:
            g['planned']=sum(any(o['name']==labels[k] for o in program('detail',k)['objects']) for k in take)
            g['replaced']=sum(any(o['name']==labels[k] and 'regions' in o for o in program('detail',k)['objects']) for k in take)
        g['empty']=sum(not program('detail',k)['objects'] for k in take)
        g['activated']=sum(bool(program('detail',k)['paintProgram']['selected']) for k in take)
        paired={}
        for m in methods:
            v=np.array([metrics(m,k) for k in take]).reshape(-1,2,len(fields)).mean(1)
            paired[m]=v
            r=g[m]={f:float(v[:,j].mean()) for j,f in enumerate(fields) if target or j}
            r['correct']=int(v[:,1].sum()*2)
            r['unique']=len({hashes[m+'/'+k] for k in take})
            if target:r['detected']=[sum(detection(m,k)>=t for k in take) for t in (.3,.5,.7)]
        if group in ('all','objects','random','open','parts','patterns'):
            for m in ['contact','grid','regions','source','remix','reference']:
                x=paired['detail']-paired[m]
                g['detail_minus_'+m]={f:summary(x[:,j]) for j,f in enumerate(fields) if target or j}
    out['paired']={}
    for first,second in [('regions','grid'),('detail','regions'),('remix','detail'),('detail','contact'),('source','detail')]:
        diff=np.array([np.subtract(metrics(first,k),metrics(second,k)) for k in keys[:128]]).reshape(64,2,len(fields)).mean(1)
        out['paired'][first+'_minus_'+second]={field:summary(v) for field,v in zip(fields,diff.T)}
    out['memory_bytes']=dict(detail=max(r['rss'] for (m,k),r in plans.items() if m=='detail'),
             reference=max(r['rss_kb'] for r in reference)*1024,cuda=max(r['peak_gpu'] for r in reference))
    out['timing_ms']={}
    for m,file in [('reference','reference_ms'),('detail','export_ms')]:
        if Path(file+'.json').exists():
            times=read(file)
            assert set(times)=={m+'/'+k+'.png' for k in keys}
            v=list(times.values())
            out['timing_ms'][m]=dict(mean=float(np.mean(v)),p50_p95=np.percentile(v,[50,95]).tolist())
    if Path('similarity.json').exists():
        sim=read('similarity')
        assert set(sim)=={k+'.png' for k in hashes}
        with packed('../structure/checkpoint') as f:sources=json.load(f.extractfile('source_info.json'))
        with packed('../views/checkpoint') as f:sources.update(json.load(f.extractfile('credits.json')))
        sources.update(read('../support/supports')['credits'])
        verified={s['image_id']:s['sha256'] for s in sources.values()}
        for v in sim.values():assert v['source_id'] in gallery and v['source_sha256']==verified[v['source_id']]
        out['reuse']={}
        for m in methods:
            vals=[sim[m+'/'+k+'.png'] for k in keys]
            hits=None if m=='reference' else sum(v['source_id'] in {sources[s]['image_id'] for o in program(m,k)['objects'] for s in o.get('ids',[])} for k,v in zip(keys,vals))
            out['reuse'][m]=dict(nearest=np.percentile([v['cosine'] for v in vals],[50,95,100]).tolist(),nearest_used=hits)
    for k,g in out['groups'].items():
        print(k,g.get('planned'),g['activated'],[(m,g[m].get('detected',[0,0])[1],g[m]['correct']) for m in methods])
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
