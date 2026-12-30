"""Offline audit. Resample independent captions preserving seeds."""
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
    methods=['joint','pose','scale','coupled','material','actors','context','reference']
    with packed('archive') as a:
        plans={(r['method'],r['key']):r for r in map(json.loads,a.extractfile('traces.jsonl'))}
        det=json.load(a.extractfile('detections.json'))
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        hashes={f.removesuffix('.png'):h for h,f in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        reference=list(map(json.loads,a.extractfile('reference_run.jsonl')))
    assert len(plans)==1344 and len(det)==len(scores)==len(hashes)==1536 and len(reference)==192
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    gallery=set(read('gallery'))
    assert len({p['image'] for p in prompts if 'image' in p})==80
    assert not gallery.intersection(p.get('image') for p in prompts)
    def program(m,k):return plans[m,k]['program']
    def prompt(k):return prompts[int(k[:2])]
    def objs(m,k):return program(m,k)['objects']
    def people(m,k):return [o for o in objs(m,k) if o.get('pose')]
    def targets(m,k):return [o for o in people(m,k) if o.get('adjustment')]
    def actual(m,k):
        return any(o['adjustment']['prop']==prompt(k).get('surface') for o in targets(m,k))
    for k in keys:
        if not people('joint',k):
            assert len({hashes[m+'/'+k] for m in methods[:-1]})==1
        for m in methods[1:-1]:
            assert [o['name'] for o in objs('joint',k)]==[o['name'] for o in objs(m,k)]
        # Control arms should have identical skeletons when only appearance differs.
        for m,n in [('joint','material'),('coupled','actors'),('actors','context')]:
            assert [o['pose']['joints'] for o in people(m,k)]==[o['pose']['joints'] for o in people(n,k)],(m,n,k)
    out=dict(gallery=len(gallery),groups={})
    def detection(m,k,t=.5):
        p=prompt(k)
        a,b=[det[m+'/'+k].get(p[label],[0]*5) for label in ('subject','surface')]
        both=min(a[0],b[0])>=t
        dx=min(a[3],b[3])-max(a[1],b[1])
        dy=min(a[4],b[4])-max(a[2],b[2])
        overlap=both and dx>0 and dy>0
        higher=a[2]+a[4]<b[2]+b[4]
        # Loose 2D screen. A held object need only overlap the person box.
        aligned=overlap and (p['group']=='handheld' or higher)
        return [a[0]>=t,b[0]>=t,both,aligned]
    for group,take in [
        ('seating',keys[:32]),('riding',keys[32:64]),('boards',keys[64:96]),('handheld',keys[96:128]),
        ('interactions',keys[:128]),('random',keys[128:160]),('open',keys[160:]),
        ('matched',[k for k in keys[:128] if actual('actors',k)]),('all',keys)]:
        targeted=group not in ('random','open','all')
        g=out['groups'][group]=dict(n=len(take))
        g['person_planned']=sum(bool(people('joint',k)) for k in take)
        g['adjusted']=sum(bool(targets('actors',k)) for k in take)
        g['background_only']=sum(not objs('joint',k) for k in take)
        if targeted:
            g['both_planned']=sum({'person',prompt(k)['surface']}<={o['name'] for o in objs('joint',k)} for k in take)
            g['bound_to_intended']=sum(actual('actors',k) for k in take)
        fields=['retrieval','align','aesthetic','diversity']
        if targeted:fields+=['person','prop','both','aligned']
        clustered={}
        def metrics(m,k):
            r=scores[m,k]
            v=[r['rank']==1,r['align'],r['aesthetic'],scores[m,k[:-1]+'0']['seed_distance']]
            return v+detection(m,k) if targeted else v
        for m in methods:
            x=np.asarray([metrics(m,k) for k in take],float)
            g[m]={f:float(v) for f,v in zip(fields,x.mean(0))}
            g[m]['unique']=len({hashes[m+'/'+k] for k in take})
            g[m]['correct']=int(x[:,0].sum())
            g[m]['changed']=sum(hashes[m+'/'+k]!=hashes['joint/'+k] for k in take)
            if targeted:g[m]['counts']=[np.sum([detection(m,k,t) for k in take],axis=0).tolist() for t in (.3,.5,.7)]
            if group!='matched':clustered[m]=x.reshape(-1,2,x.shape[1]).mean(1)
        if clustered:
            for m,b in [('pose','joint'),('scale','joint'),('coupled','joint'),('material','joint'),
                        ('actors','joint'),('actors','coupled'),('actors','material'),('actors','reference'),
                        ('context','actors'),('context','reference')]:
                diff=clustered[m]-clustered[b]
                g[m+'_minus_'+b]={f:summary(d) for f,d in zip(fields,diff.T)}
        print(group,g['n'],[(m,g[m]['correct']) for m in methods])
    from collections import Counter
    out['donors']={}
    for m in ['material','actors','context']:
        rows=[o['actor'] for k in keys for o in people(m,k) if 'actor' in o]
        cnt=Counter(r['shape'] for r in rows)
        same=[]
        for k in keys[::2]:
            a,b=[[o['actor']['shape'] for o in people(m,key) if 'actor' in o] for key in [k,k[:-1]+'1']]
            if a and b:same.append(a==b)
        out['donors'][m]=dict(instances=len(rows),distinct=len(cnt),top=cnt.most_common(5),
             with_caption_cues=sum(bool(r.get('cues')) for r in rows),
             same_both_seeds=[sum(same),len(same)],pose_error=float(np.mean([r['error'] for r in rows])))
    out['memory_bytes']=dict(actors=max(r['rss'] for (m,k),r in plans.items() if m=='actors'),
             reference=max(r['rss_kb'] for r in reference)*1024,cuda=max(r['peak_gpu'] for r in reference))
    out['timing_ms']={}
    for m,file in [('reference','reference_ms'),('actors','export_ms')]:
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
        sources.update(read('actor_credits'))
        verified={s['image_id']:s['sha256'] for s in sources.values()}
        for v in sim.values():assert v['source_id'] in gallery and v['source_sha256']==verified[v['source_id']]
        out['reuse']={}
        for m in methods:
            vals=[sim[m+'/'+k+'.png'] for k in keys]
            hits=None if m=='reference' else sum(v['source_id'] in {sources[s]['image_id'] for o in program(m,k)['objects'] for s in o.get('ids',[])} for k,v in zip(keys,vals))
            out['reuse'][m]=dict(nearest=np.percentile([v['cosine'] for v in vals],[50,95,100]).tolist(),nearest_used=hits)
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
