"""Summarize paired draws without counting two seeds as independent prompts."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from build import packed

METHODS=['camera','boxes','snap','contact','reference']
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
        contacts=json.load(a.extractfile('contacts.json'))
        traces=[json.loads(x) for x in a.extractfile('traces.jsonl')]
        scores=json.load(a.extractfile('scores.json'))
        detections=json.load(a.extractfile('detections.json'))
        hashes={k.removesuffix('.png'):h for h,k in (l.decode().split() for l in a.extractfile('hashes.txt'))}
    assert len(hashes)==len(scores)==len(detections)==960 and len(traces)==768
    data={(r['method'],r['key']):r for r in scores}
    trace={(r['method'],r['key']):r['program'] for r in traces}
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    ids=set(read('gallery'))
    assert not ids & {p.get('image') for p in prompts}
    nearest=read('similarity')
    assert set(nearest)=={k+'.png' for k in hashes}
    with packed('../structure/checkpoint') as f:
        sources=json.load(f.extractfile('source_info.json'))
    with packed('../views/checkpoint') as f:
        sources.update(json.load(f.extractfile('credits.json')))
    sources.update(read('supports')['credits'])
    photos={r['image_id']:r['sha256'] for r in sources.values()}
    assert ids<=set(photos)
    for x in nearest.values():assert x['source_id'] in ids and x['source_sha256']==photos[x['source_id']]
    def signature(p):
        return [(o['name'],o.get('ids'),o.get('key'),(o.get('form') or {}).get('view'),o.get('parts')) for o in p['objects']]
    for k in keys:
        p=trace['boxes',k]
        for m in METHODS[1:4]:
            q=trace[m,k]
            assert signature(p)==signature(q) and p['setting']==q['setting'] and p['links']==q['links'],(m,k)
            assert p['camera'].get('original')==q['camera'].get('original')
    out=dict(same_support_inputs=len(keys),gallery=len(ids),available_sources=len(photos),
             empty_foreground=[sum(not trace['contact',k]['objects'] for k in keys[2*l:2*h])
                               for l,h,n in SETS.values()])
    out['reuse']={}
    for m in METHODS:
        vals=[nearest[m+'/'+k+'.png'] for k in keys]
        matches=sum(r['source_id'] in {photosrc for o in trace['contact',k]['objects']
                   for photosrc in (sources[i]['image_id'] for i in (o.get('ids') or []))} for k,r in zip(keys,vals))
        out['reuse'][m]=dict(nearest_cosine=np.percentile([r['cosine'] for r in vals],[50,95,100]).tolist(),
           nearest_in_contact_plan=matches,unique_png=len({hashes[m+'/'+k] for k in keys}))
    out['active']=[sum(trace['contact',k]['support']['active'] for k in keys[2*l:2*h])
                   for l,h,n in SETS.values()]
    layers=read('layers')
    on=keys[:64:4]+keys[1:64:4]
    out['layers']={}
    for m in METHODS[:-1]:
        v=[layers[m+'/'+k] for k in on]
        out['layers'][m]=dict(
            mean_touch=np.mean([x['touch']/max(1,x['columns']) for x in v]),
            touching=sum(x['touch']>=.1*max(1,x['columns']) for x in v),
            subject_covered=np.mean([x['both']/x['totalA'] if not x['foreground'] else 0 for x in v]),
            support_covered=np.mean([x['both']/x['totalB'] if x['foreground'] else 0 for x in v]),
            support_over_half=sum(x['foreground'] and x['both']>.5*x['totalB'] for x in v))
    def summarize(methods,labels,scores,detect,contact,progs):
        scores=[r for r in scores if int(r['key'][:2])<32]
        progs=[r for r in progs if int(r['key'][:2])<32]
        results={}
        for m in methods:
            rows=[r for r in scores if r['method']==m]
            def event(r):
                k=r['key']
                p=labels[int(k[:2])]
                f=m+'/'+k
                seen=all(detect[f].get(p[q],[0])[0]>=.5 for q in ('label','target'))
                mask=contact[f]
                good=[int(seen and bool(mask) and mask['above'] and mask['overlap']<.5 and x>=.1)
                      for x in (mask['close'] if mask else [0]*3)]
                return [int(seen),*good,int(r['rank']==1)]
            payload={}
            for rel in ('on','beside'):
                sub=[r for r in rows if labels[int(r['key'][:2])]['relation']==rel]
                if not sub:continue
                v=np.array([event(r) for r in sub])
                payload[rel]=dict(count=len(sub),both=int(v[:,0].sum()),touch=v[:,1:4].sum(0).tolist(),
                                  retrieval=int(v[:,4].sum()),aesthetic=np.mean([r['aesthetic'] for r in sub]))
            if 'beside' in payload:
                ordered=sorted(rows,key=lambda r:r['key'])
                t=np.array([event(r) for r in ordered]).reshape(16,2,2,5)
                payload['matched']=int((t[:,0,:,2]*t[:,1,:,0]*(1-t[:,1,:,2])).sum())
            results[m]=payload
        differences=[]
        for m in ('camera','contact'):
            sub=sorted([r for r in scores if r['method']==m and labels[int(r['key'][:2])]['relation']=='on'],key=lambda r:r['key'])
            differences.append(np.array([event(r)[2] for r in sub]).reshape(-1,2).mean(1))
        results['change_ci']=summary(differences[1]-differences[0])
        results['activated']=sum(r['method']=='contact' and r['program']['support']['active'] for r in progs)
        return results
    out['geometry']=summarize(METHODS,prompts,scores,detections,contacts,traces)
    with packed('observed/archive') as a:
        labels=read('observed/prompts')
        assert not set(p['image'] for p in labels)&(ids|{p.get('image') for p in prompts})
        v=[json.loads(x) for x in a.extractfile('traces.jsonl')]
        ds=json.load(a.extractfile('detections.json'))
        cs=json.load(a.extractfile('contacts.json'))
        ss=json.load(a.extractfile('scores.json'))
        assert len(v)==128 and len(ss)==len(ds)==len(cs)==192
        out['observed']=summarize(['camera','contact','reference'],labels,ss,ds,cs,v)
        seen={r['key']:r for r in v if r['method']=='camera'}
        out['observed']['unchanged']=sum(seen[q['key']]['program']['objects']==q['program']['objects']
                                        for q in v if q['method']=='contact')
    out['memory']=dict(cpu_contact_max_rss=max(r['rss'] for r in traces if r['method']=='contact'))
    with packed('archive') as ar:
        ref=[json.loads(x) for x in ar.extractfile('reference_run.jsonl')]
        out['memory'].update(reference_max_rss_kb=max(r['rss_kb'] for r in ref),reference_gpu_bytes=max(r['peak_gpu'] for r in ref))
    out['timing']={}
    for m,f in [('reference','reference_ms'),('contact','export_ms')]:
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
                      'unchanged':sum(hashes[m+'/'+k]==hashes['camera/'+k] for k in take)}
        features=['align','top1','aesthetic','seed_distance']
        if name=='controlled':features+=['right','margin','assigned','both','subject']
        for field in features:
            values={}
            for m in METHODS:
                v=[metric(m,k,field) for k in take if field!='seed_distance' or k.endswith('0')]
                values[m]=np.array(v).reshape(n,-1).mean(1)
                stats[m][field]=np.mean(v)
            for m in METHODS:
                if m=='contact':continue
                stats.setdefault('vs_'+m,{})[field]=summary(values['contact']-values[m])
        out[name]=stats
    out['open_families']={prompts[i]['group']:{m:sum(data[m,k]['rank']==1 for k in keys[2*i:2*i+8]) for m in METHODS} for i in range(64,96,4)}
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')
    print('All checks passed')
    for s in SETS:
        for m in METHODS:print(s,m,out[s][m])
if __name__=='__main__':main()
