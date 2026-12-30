"""Offline audit. Resample independent captions preserving seeds."""
from pathlib import Path
import json
import numpy as np
import gzip
from build import packed

def read(f):return json.loads(Path(f+'.json').read_text())
def summary(values):
    x=np.array(values,dtype=float)
    res=np.random.default_rng(88103).choice(x,(10000,len(x))).mean(1)
    return [float(x.mean()),*np.percentile(res,[2.5,97.5]).tolist()]

def main():
    prompts=read('prompts')
    methods=['joint','roles','layout','frames','supplied','guided','reference']
    with packed('archive') as a:
        plans={(r['method'],r['key']):r for r in map(json.loads,a.extractfile('traces.jsonl'))}
        det=json.load(a.extractfile('detections.json'))
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        hashes={f.removesuffix('.png'):h for h,f in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        reference=list(map(json.loads,a.extractfile('reference_run.jsonl')))
    assert len(plans)==1152 and len(det)==len(scores)==len(hashes)==1344 and len(reference)==192
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    gallery=set(read('gallery'))
    assert len({p['image'] for p in prompts if 'image' in p})==80
    assert not gallery.intersection(p.get('image') for p in prompts)
    def program(m,k):return plans[m,k]['program']
    def prompt(k):return prompts[int(k[:2])]
    def objs(m,k):return program(m,k)['objects']
    labels=read('plans')
    train=json.loads(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('checkpoint').glob('f*.chunk')))))
    ids={r[0] for r in train['frames']}
    assert not ids.intersection(p.get('image') for p in prompts)
    assert len(labels)==len(prompts)==96
    expected=[]
    for i,row in enumerate(labels):
        assert row['index']==i
        spec=row['spec']
        parts=spec.split('|') if spec!='-' else []
        names=[n if n in train['names'] else n.split(' ',1)[1] for n in parts[::2]]
        assert set(names)<=set(train['names'])
        edges=set()
        for j,term in enumerate(parts[1::2]):
            if term=='near':continue
            a,b=names[j:j+2]
            if term.startswith('<'):term=term[1:];a,b=b,a
            if term=='beside':a,b=sorted([a,b])
            edges.add((a,term,b))
        expected.append((names,edges))
    def target(k):return expected[int(k[:2])]
    def graph(m,k):
        os=objs(m,k)
        names=[o['name'] for o in os]
        edges=set()
        for e in program(m,k)['links']:
            a,b=names[e['s']],names[e['t']]
            if e['r']=='beside':a,b=sorted([a,b])
            edges.add((a,e['r'],b))
        return names,edges
    for k in keys:
        for m in methods[:-1]:
            x=program(m,k)['frame']
            assert x['mode']==m
            assert all(n['image'] in ids for n in x.get('neighbors',[]))
            if 'source' in x.get('transfer',{}):assert x['transfer']['source'] in ids
            if m in ('supplied','guided'):
                assert graph(m,k)[0]==target(k)[0] and target(k)[1]<=graph(m,k)[1],(m,k,graph(m,k),target(k))
            else:assert 'spec' not in x
        for a,b in [('joint','layout'),('roles','frames'),('supplied','guided')]:
            assert graph(a,k)==graph(b,k)
            if 'source' not in program(b,k)['frame']['transfer']:
                assert hashes[a+'/'+k]==hashes[b+'/'+k]
    def detected(m,k,t=.5):
        return {n:x[1:] for n,x in det[m+'/'+k].items() if x[0]>=t}
    def screenable(k):return [(a,r,b) for a,r,b in target(k)[1] if a!=b and r in ('on','inside','hold','ride','beside','above','below')]
    def visible(boxes,e):
        a,r,b=e
        if a not in boxes or b not in boxes:return False
        x,y,X,Y=boxes[a];u,v,U,V=boxes[b]
        cx,cy=(x+X)/2,(y+Y)/2
        up=cy<(v+V)/2
        overlap=min(X,U)>max(x,u) and min(Y,V)>max(y,v)
        if r=='beside':return abs(cx-(u+U)/2)>.25*(X-x+U-u)
        if r=='above':return up
        if r=='below':return not up
        if r=='inside':return u<cx<U and v<cy<V
        return overlap and (r=='hold' or up)
    def f1(a,b):return 2*len(a&b)/(len(a)+len(b)) if a or b else 1.
    def metrics(m,k):
        sc=scores[m,k]
        truth=set(target(k)[0]);observed=set(detected(m,k))
        return [sc['rank']==1,sc['align'],sc['aesthetic'],scores[m,k[:-1]+'0']['seed_distance'],
                f1(truth,observed)]
    out=dict(gallery=len(gallery),train=len(ids),terms=len(train['terms']),groups={})
    for name,indices in [('random',range(48)),('relation',range(48,80)),('open',range(80,96)),
                         ('all',range(96)),('no_flag',[i for i,r in enumerate(labels) if not r['unsupported']]),
                         ('flagged',[i for i,r in enumerate(labels) if r['unsupported']])]:
        take=[k for k in keys if int(k[:2]) in indices]
        rel=[k for k in take if screenable(k)]
        named=[k for k in take if target(k)[0]]
        g=out['groups'][name]=dict(draws=len(take),with_subject=len(named),with_screen=len(rel),
            expected_labels=sum(len(set(target(k)[0])) for k in take),expected_edges=sum(len(target(k)[1]) for k in take),
            omissions=sum(len(labels[i]['unsupported']) for i in indices))
        mat={}
        fields=('retrieval','align','aesthetic','diversity','detector_f1')
        for m in methods:
            vals=np.array([metrics(m,k) for k in take])
            mat[m]=vals.reshape(-1,2,5).mean(1)
            rec=g[m]=dict(zip(fields,vals.mean(0).tolist()))
            rec.update(correct=int(vals[:,0].sum()),unique=len({hashes[m+'/'+k] for k in take}),
                detected=sum(len(set(target(k)[0])&set(detected(m,k))) for k in take),
                all_detected=sum(set(target(k)[0])<=set(detected(m,k)) for k in named),
                screen=[sum(all(visible(detected(m,k,t),e) for e in screenable(k)) for k in rel) for t in (.3,.5,.7)])
            if m=='reference':continue
            rec.update(changed=sum(hashes[m+'/'+k]!=hashes['joint/'+k] for k in take),
                applied=sum('source' in program(m,k)['frame'].get('transfer',{}) for k in take),
                planned=sum(len(set(graph(m,k)[0])&set(target(k)[0])) for k in take),
                proposed=sum(len(set(graph(m,k)[0])) for k in take),
                plan_f1=float(np.mean([f1(set(target(k)[0]),set(graph(m,k)[0])) for k in take])),
                exact=sum(set(graph(m,k)[0])==set(target(k)[0]) for k in take),
                matched_edges=sum(len(target(k)[1]&graph(m,k)[1]) for k in take),
                empty=sum(not objs(m,k) for k in take))
        for a,b in [('roles','joint'),('layout','joint'),('frames','joint'),('frames','roles'),
                    ('supplied','joint'),('guided','frames'),('frames','reference'),('guided','supplied')]:
            diff=mat[a]-mat[b]
            rec=g[a+'_minus_'+b]={f:summary(d) for f,d in zip(fields,diff.T)}
            if rel:
                d=np.array([int(all(visible(detected(a,k),e) for e in screenable(k)))-
                            int(all(visible(detected(b,k),e) for e in screenable(k))) for k in rel])
                rec['screen']=summary(d.reshape(-1,2).mean(1))
        print(name,[g[m]['correct'] for m in methods])
    out['memory_bytes']=dict(frames=max(r['rss'] for (m,k),r in plans.items() if m=='frames'),
             reference=max(r['rss_kb'] for r in reference)*1024,cuda=max(r['peak_gpu'] for r in reference))
    out['timing_ms']={}
    for m,file in [('reference','reference_ms'),('frames','export_ms')]:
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
