"""Offline audit. Resample independent captions or swap pairs, preserving seeds."""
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
    methods=['detail','scope','seat','joint','reference']
    with packed('archive') as a:
        plans={(r['method'],r['key']):r for r in map(json.loads,a.extractfile('traces.jsonl'))}
        det=json.load(a.extractfile('detections.json'))
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        hashes={f.removesuffix('.png'):h for h,f in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        reference=list(map(json.loads,a.extractfile('reference_run.jsonl')))
    assert len(plans)==768 and len(det)==len(scores)==len(hashes)==960 and len(reference)==192
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    gallery=set(read('gallery'))
    assert len({p['image'] for p in prompts if 'image' in p})==48
    assert not gallery.intersection(p.get('image') for p in prompts)
    def program(m,k):return plans[m,k]['program']
    def count(ids):return sum(bool(s) for s in ids)
    for k in keys:
        for m,b in [('seat','detail'),('joint','scope')]:
            if 'seat' not in program(m,k)['binding']:
                assert hashes[m+'/'+k]==hashes[b+'/'+k],(m,b,k)
    out=dict(gallery=len(gallery),groups={})
    def lookup(k):return prompts[int(k[:2])]
    def groupid(k):
        p=lookup(k)
        return p.get('pair',p['index'])
    def seat(m,k,t=.5):
        p=lookup(k)
        a,b=[det[m+'/'+k].get(p[label],[0]*5) for label in ('subject','surface')]
        both=a[0]>=t and b[0]>=t
        # A necessary box arrangement for ordinary sitting, not proof of contact.
        aligned=both and a[2]+a[4]<b[2]+b[4] and a[1]<b[3] and b[1]<a[3]
        return [a[0]>=t,b[0]>=t,both,aligned]
    for name,take in [
            ('swap',keys[:64]),('parts',keys[:48]),('whole',keys[48:64]),
            ('seat',keys[64:128]),('chair',[k for k in keys if lookup(k).get('surface')=='chair']),
            ('bench',[k for k in keys if lookup(k).get('surface')=='bench']),
            ('couch',[k for k in keys if lookup(k).get('surface')=='couch']),
            ('random',keys[128:160]),('open',keys[160:]),('natural',keys[64:160]),('all',keys)]:
        targeted=name in ('seat','chair','bench','couch')
        swaps=name in ('swap','parts','whole')
        indices=sorted(set(groupid(k) for k in take))
        g=out['groups'][name]=dict(n=len(take),clusters=len(indices))
        g['background_only']=count(not program('joint',k)['objects'] for k in take)
        g['interventions']=count(hashes['joint/'+k]!=hashes['detail/'+k] for k in take)
        g['placed']=count('seat' in program('joint',k)['binding'] for k in take)
        edits=[e for k in take for e in program('joint',k)['binding']['edits']]
        g['edits']=[len(edits),count(e.get('pixels',0)>0 for e in edits)]
        if targeted:
            g['planned']=count({lookup(k)['subject'],lookup(k)['surface']}<=
                {o['name'] for o in program('joint',k)['objects']} for k in take)
        clustered={}
        fields=['retrieval','align','aesthetic','diversity']
        if targeted:fields+=['subject','surface','both','aligned']
        if swaps:fields+=['preference','assignment','margin','swap_distance']
        for m in methods:
            def metrics(k):
                r=scores[m,k]
                v=[r['rank']==1,r['align'],r['aesthetic'],scores[m,k[:-1]+'0']['seed_distance']]
                if targeted:v+=seat(m,k)
                if swaps:
                    other=f"{int(k[:2])^1:02d}-{k[-1]}"
                    assert lookup(k)['seeds']==lookup(other)['seeds']
                    joint=r['margin']+scores[m,other]['margin']
                    def win(x):return 1 if x>0 else 0 if x<0 else .5
                    v+=[win(r['margin']),win(joint),r['margin'],r['pair_distance']]
                return v
            x=np.asarray([metrics(k) for k in take],float)
            clustered[m]=np.stack([x[[groupid(k)==i for k in take]].mean(0) for i in indices])
            g[m]={f:float(v) for f,v in zip(fields,x.mean(0))}
            g[m]['unique']=len({hashes[m+'/'+k] for k in take})
            g[m]['correct']=int(x[:,0].sum())
            if targeted:g[m]['counts']=[np.sum([seat(m,k,t) for k in take],axis=0).tolist() for t in (.3,.5,.7)]
        for m in ('detail','scope','seat','reference'):
            diff=clustered['joint']-clustered[m]
            g['joint_minus_'+m]={f:summary(d) for f,d in zip(fields,diff.T)}
        print(name,g['n'],g['interventions'],[(m,g[m]['correct']) for m in methods])
    # Overall point estimates weight all images equally. Resample the clusters
    # within each stratum to keep the color-pair fraction fixed.
    for m in ('detail','scope','seat','reference'):
        for j,field in enumerate(['retrieval','align','aesthetic','diversity']):
            def extract(method,k):
                r=scores[method,k]
                return (r['rank']==1,r['align'],r['aesthetic'],scores[method,k[:-1]+'0']['seed_distance'])[j]
            rng=np.random.default_rng(88103)
            sample=np.zeros(10000)
            base=0
            for section,size in [(keys[:64],4),(keys[64:128],2),(keys[128:160],2),(keys[160:],2)]:
                vals=np.array([float(extract('joint',k))-float(extract(m,k)) for k in section]).reshape(-1,size).mean(1)
                weight=len(section)/192
                base+=vals.mean()*weight
                sample+=rng.choice(vals,(10000,len(vals))).mean(1)*weight
            out['groups']['all']['joint_minus_'+m][field]=[float(base),*np.percentile(sample,[2.5,97.5]).tolist()]
    out['memory_bytes']=dict(joint=max(r['rss'] for (m,k),r in plans.items() if m=='joint'),
             reference=max(r['rss_kb'] for r in reference)*1024,cuda=max(r['peak_gpu'] for r in reference))
    out['timing_ms']={}
    for m,file in [('reference','reference_ms'),('joint','export_ms')]:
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
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
