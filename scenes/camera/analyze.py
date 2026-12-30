"""Summarize paired draws without counting two seeds as independent prompts."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from build import packed

METHODS=['fixed','category','scale','camera','reference']
SETS={'controlled':(0,32,16),'natural':(32,64,32),'open':(64,96,8)}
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
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    directed=read('probe')
    detections.update(read('directed'))
    assert len(directed)==64 and len(detections)==1024
    ids=set(read('gallery'))
    assert not ids & {p.get('image') for p in prompts}
    nearest=read('similarity')
    assert set(nearest)=={k+'.png' for k in hashes}
    with packed('../structure/checkpoint') as f:
        sources=json.load(f.extractfile('source_info.json'))
    with packed('../views/checkpoint') as f:
        sources.update(json.load(f.extractfile('credits.json')))
    photos={r['image_id']:r['sha256'] for r in sources.values()}
    assert ids<=set(photos)
    for x in nearest.values():assert x['source_id'] in ids and x['source_sha256']==photos[x['source_id']]
    def signature(p):
        return [(o['name'],o.get('ids'),o.get('key'),(o.get('form') or {}).get('view'),o.get('parts')) for o in p['objects']]
    for k in keys:
        p=trace['fixed',k]
        for m in METHODS[1:4]:
            q=trace[m,k]
            assert signature(p)==signature(q) and p['setting']==q['setting'] and p['links']==q['links'],(m,k)
            assert p['camera'].get('original')==q['camera'].get('original')
    out=dict(identical_content=len(keys),gallery=len(ids),available_sources=len(photos),
             empty_foreground=[sum(not trace['camera',k]['objects'] for k in keys[2*l:2*h])
                               for l,h,n in SETS.values()])
    out['reuse']={}
    for m in METHODS:
        vals=[nearest[m+'/'+k+'.png'] for k in keys]
        matches=sum(r['source_id'] in {photosrc for o in trace['camera',k]['objects']
                   for photosrc in (sources[i]['image_id'] for i in (o.get('ids') or []))} for k,r in zip(keys,vals))
        out['reuse'][m]=dict(nearest_cosine=np.percentile([r['cosine'] for r in vals],[50,95,100]).tolist(),
           nearest_in_camera_plan=matches,unique_png=len({hashes[m+'/'+k] for k in keys}))
    def location(m,i,j,plan):
        k=f'{i:02d}-{j}'
        name=prompts[i]['label']
        if plan and m=='directed':
            box=directed[k]['boxes'].get(name)
            if not box:return None
            x,y,w,h=box
        elif plan:
            obj=next((o for o in trace[m,k]['objects'] if o['name']==name),None)
            if not obj:return None
            x,y,w,h=obj['box']
        else:
            box=detections[m+'/'+k].get(name)
            if not box or box[0]<.5:return None
            _,x,y,right,bottom=box
            w,h=right-x,bottom-y
        return (max(w,h) if i<16 else x+w/2)/1024
    def measure(m,lo,plan):
        pairs=[(location(m,i,j,plan),location(m,i+1,j,plan)) for i in range(lo,lo+16,2) for j in [0,1]]
        valid=[p for p in pairs if None not in p]
        delta=[(x-y if lo==0 else y-x) for x,y in valid]
        strict=sum(x>=.65 and y<=.40 if lo==0 else x<=.4 and y>=.6 for x,y in valid)
        return dict(both_visible=len(valid),correct_order=sum(d>1e-6 for d in delta),
                    substantial=sum(d>=.1 for d in delta),strict=strict,
                    mean_difference=np.mean(delta) if delta else None,values=pairs)
    for key,lo in [('scale',0),('horizontal',16)]:
        out[key]={m:measure(m,lo,False) for m in METHODS+['directed']}
        out[key+'_plan']={m:measure(m,lo,True) for m in METHODS[:-1]+['directed']}
    out['memory']=dict(cpu_camera_max_rss=max(r['rss'] for r in traces if r['method']=='camera'))
    with packed('archive') as ar:
        ref=[json.loads(x) for x in ar.extractfile('reference_run.jsonl')]
        out['memory'].update(reference_max_rss_kb=max(r['rss_kb'] for r in ref),reference_gpu_bytes=max(r['peak_gpu'] for r in ref))
    out['timing']={}
    for m,f in [('reference','reference_ms'),('camera','export_ms')]:
        if not Path(f+'.json').exists():continue
        times=read(f)
        assert len(times)==192 and all(k.removesuffix('.png') in hashes for k in times)
        out['timing'][m]=dict(p50_p95=np.percentile(list(times.values()),[50,95]).tolist(),mean=np.mean(list(times.values())))
    def metric(m,k,name):
        r=data[m,k]
        if name=='top1':return float(r['rank']==1)
        if name=='subject':return float(detections[m+'/'+k].get(prompts[int(k[:2])]['label'],[0])[0]>=.5)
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
                      'unchanged':sum(hashes[m+'/'+k]==hashes['fixed/'+k] for k in take)}
        features=['align','top1','aesthetic','seed_distance']
        if name=='controlled':features+=['right','margin','assigned','both','subject']
        for field in features:
            values={}
            for m in METHODS:
                v=[metric(m,k,field) for k in take if field!='seed_distance' or k.endswith('0')]
                values[m]=np.array(v).reshape(n,-1).mean(1)
                stats[m][field]=np.mean(v)
            for m in METHODS:
                if m=='camera':continue
                stats.setdefault('vs_'+m,{})[field]=summary(values['camera']-values[m])
        out[name]=stats
    out['open_families']={prompts[i]['group']:{m:sum(data[m,k]['rank']==1 for k in keys[2*i:2*i+8]) for m in METHODS} for i in range(64,96,4)}
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')
    print('All checks passed')
    for s in SETS:
        for m in METHODS:print(s,m,out[s][m])
if __name__=='__main__':main()
