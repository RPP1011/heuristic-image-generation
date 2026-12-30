"""Audit counterfactual relations, source consistency, natural captions and cost."""
from pathlib import Path
import json,gzip
import numpy as np
from build import packed

METHODS=['photo','tone','shuffle','vote','sample','primary','reference']
def ci(x):
    rng=np.random.default_rng(590)
    means=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    return [float(x.mean()),*np.percentile(means,[2.5,97.5]).tolist()]

def target(prompt,centers):
    a,b=prompt['expected']
    if a not in centers or b not in centers:return 'missing'
    direction=prompt['relation']
    j=int(direction in ('above','below'))
    delta=(centers[a][j]-centers[b][j])*(1 if direction in ('right','below') else -1)
    return 'success' if delta>0 else 'reversed'

def main():
    with packed('archive') as ar:
        def obj(file):return json.load(ar.extractfile(file))
        def stream(file):return [json.loads(x) for x in ar.extractfile(file)]
        s={(r['method'],r['key']):r for r in obj('scores.json')}
        d=obj('detections.json')
        h={k:v for v,k in (r.decode().split() for r in ar.extractfile('hashes.txt'))}
        rows={(r['method'],r['key']):r for r in stream('traces.jsonl')}
        ref=stream('reference_run.jsonl')
    assert len(s)==len(d)==len(h)==768 and len(ref)==128 and len(rows)==640
    with packed('extension') as ar:
        extra=list(map(json.loads,ar.extractfile('traces.jsonl')))
        assert len(extra)==128
        for r in extra:
            k=r['key']
            h['primary/'+k+'.png']=r['sha256']
            rows['primary',k]=r
        s.update({('primary',r['key']):r for r in json.load(ar.extractfile('scores.json')) if r['method']=='primary'})
        d.update({k:v for k,v in json.load(ar.extractfile('detections.json')).items() if k.startswith('primary/')})
    assert len(s)==len(d)==len(h)==896
    prompts=json.loads(Path('prompts.json').read_text())
    keys=[f'{i:02d}-{j}' for i in range(64) for j in (0,1)]
    def scene(m,k):return rows[m,k]['program']
    for k in keys:
        baseline=scene('photo',k)
        def concepts(p):return [(o['key'],o['name'],o['color'],o.get('term')) for o in p['objects']]
        for m in METHODS[:-1]:
            p=scene(m,k)
            assert p['setting']==baseline['setting'] and p['policy']=='selective'
            assert concepts(p)==concepts(baseline)
            assert p['links']==baseline['links']
            for a,b in zip(p['objects'],baseline['objects']):
                if 'form' in a:
                    assert all(a['form'][j]==b['form'][j] for j in ['view','flip','z'])
        for m in METHODS[1:-1]:
            for a,b in zip(scene(m,k)['objects'],scene('photo',k)['objects']):
                assert a['box']==b['box'] and a['ids']==b['ids']
                assert a.get('pose')==b.get('pose')
    visible={}
    out={};ok={};top={};good={}
    for m in METHODS:
        rec=[s[m,k] for k in keys]
        report=dict(unique=len({h[m+'/'+k+'.png'] for k in keys}),
                    unchanged=sum(h[m+'/'+k+'.png']==h['photo/'+k+'.png'] for k in keys))
        top[m]=np.array([float(r['rank']==1) for r in rec])
        for label,lo,hi in [('controlled',0,64),('natural',64,128),('all',0,128)]:
            chunk=rec[lo:hi]
            report[label]=dict(top1=int(top[m][lo:hi].sum()),**{name:np.mean([x[name] for x in chunk if name in x])
                for name in ('align','aesthetic','seed_distance')})
        report['ordering']={}
        for threshold in (.3,.5,.7):
            result=[];hits=[]
            for i,k in enumerate(keys[:64]):
                centers={name:((x+u)/2,(y+v)/2) for name,(conf,x,y,u,v) in d[m+'/'+k].items() if conf>=threshold}
                result.append(target(prompts[i//2],centers))
                hits.append(sum(name in centers for name in prompts[i//2]['expected']))
            flags=np.array([float(z=='success') for z in result])
            report['ordering'][str(threshold)]=dict(subjects=int(sum(hits)),success=int(flags.sum()),horizontal=int(flags[:32].sum()),
                vertical=int(flags[32:].sum()),reversed=result.count('reversed'),missing=result.count('missing'),
                both_directions=int(flags.reshape(16,2,2).prod(1).sum()))
            if threshold==.5:
                visible[m]=np.array(hits)/2
                ok[m]=flags
                good[m]=np.array([float(z!='missing') for z in result])
        if m!='reference':
            pp=[]
            for i,k in enumerate(keys[:64]):
                centers={o['name']:(o['box'][0]+o['box'][2]/2,o['box'][1]+o['box'][3]/2)
                         for o in scene(m,k)['objects']}
                pp.append(target(prompts[i//2],centers))
            report['planned']=pp.count('success')
            report['empty_natural']=sum(not scene(m,k)['objects'] for k in keys[64:])
            report['num_inferred']=sum(bool(o.get('inferred')) for k in keys for o in scene(m,k)['objects'])
            ids=[tag for k in keys for o in scene(m,k)['objects'] if 'quilt' in o for tag in o['quilt']['ids']]
            report['donor_uses']=len(ids)
            report['all_shape_sources']=len({i for k in keys for o in scene(m,k)['objects'] for i in o['ids']})
            report['donor_ids']=len(set(ids))
            if m!='primary':report['rss_mb']=max(rows[m,k]['rss'] for k in keys)/1e6
            report['batch_ms']=np.percentile([rows[m,k]['transfer_ms'] for k in keys],[50,95]).tolist()
        else:
            report['rss_mb']=max(x['rss_kb'] for x in ref)*1024/1e6
            report['gpu_mb']=max(x['peak_gpu'] for x in ref)/1e6
            report['batch_ms']=np.percentile([x['seconds']*1000 for x in ref],[50,95]).tolist()
        out[m]=report
        print(m,report.get('planned'),report['ordering']['0.5'],report['controlled']['top1'],report['natural']['top1'])
    out['contrasts']={}
    for m,b in [('vote','tone'),('vote','shuffle'),('sample','vote'),('sample','photo'),('sample','reference'),
                ('primary','vote'),('primary','photo'),('primary','reference')]:
        out['contrasts'][m+'-'+b]=dict(order=ci((ok[m]-ok[b]).reshape(16,4).mean(1)),
           individual=ci((visible[m]-visible[b]).reshape(16,4).mean(1)),
           presence=ci((good[m]-good[b]).reshape(16,4).mean(1)),
           caption=ci((top[m]-top[b])[64:].reshape(32,2).mean(1)))
    for mode,file in [('sample','export_ms.json'),('reference','reference_ms.json')]:
        logs=json.loads(Path(file).read_text())
        assert len(logs)==128 and set(logs)=={k for k in h if k.startswith(mode+'/')}
        out[mode]['median_p95_ms']=np.percentile(list(logs.values()),[50,95]).tolist()
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
