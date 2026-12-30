"""Resample independent prompts or matched pairs, retaining all their seeds."""
from pathlib import Path
import json
import numpy as np
import gzip
from build import packed

def read(f):return json.loads(Path(f+'.json').read_text())
def summary(values,group='single'):
    x=np.asarray(values,float)
    rng=np.random.default_rng(88103)
    def boot(v):return rng.choice(v,(10000,len(v))).mean(1)
    if group=='pairs':
        res=boot(x.reshape(-1,2).mean(1))
    elif group=='all':
        assert len(x)==96
        res=(boot(x[:32].reshape(16,2).mean(1))+2*boot(x[32:]))/3
    else:res=boot(x)
    return [float(x.mean()),*np.percentile(res,[2.5,97.5]).tolist()]

def main():
    prompts=read('prompts')
    methods=['frames','plane','light','stage','world','reference']
    with packed('archive') as a:
        plans={(r['method'],r['key']):r for r in map(json.loads,a.extractfile('traces.jsonl'))}
        det=json.load(a.extractfile('detections.json'))
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        hashes={f.removesuffix('.png'):h for h,f in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        reference=list(map(json.loads,a.extractfile('reference_run.jsonl')))
    assert len(plans)==960 and len(det)==len(scores)==len(hashes)==1152 and len(reference)==192
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    gallery=set(read('gallery'))
    assert len({p['image'] for p in prompts if 'image' in p})==56
    assert not gallery.intersection(p.get('image') for p in prompts)
    def program(m,k):return plans[m,k]['program']
    def prompt(k):return prompts[int(k[:2])]
    def objs(m,k):return program(m,k)['objects']
    targets=read('targets');photos=read('photometry')
    assert len(photos)==384
    val={p['image'] for p in prompts if 'image' in p}
    training=read('statistics')
    assert not val.intersection(r[1] for r in training)
    assert len({r[1] for r in training})==len(training)
    model=read('world_model')
    for name,rec in model['light'].items():
        sub=[r[3] for r in training if r[0]==name]
        assert len(sub)==rec['n']
        assert np.median(sub,axis=0).round(4).tolist()==rec['luma']+rec['upper']+rec['lower']+rec['detail']
    for k in keys:
        p=prompt(k)
        for m in methods[:-1]:
            assert plans[m,k]['seed']==p['seeds'][int(k[-1])]
            assert objs(m,k)==objs('frames',k),(m,k)
            assert program(m,k)['links']==program('frames',k)['links']
            assert program(m,k)['setting']==program('frames',k)['setting']
        assert len({program(m,k)['world']['raster'] for m in methods[1:-1]})==1
        assert program('world',k)['world']['line']==program('stage',k)['world']['line']
    for i in range(0,32,2):
        assert prompts[i]['seeds']==prompts[i+1]['seeds']
    out=dict(gallery=len(gallery),classes=len(model['planes']),training=len(training),groups={})
    def names(k):return targets[int(k[:2])]['objects']
    def found(m,k,threshold=.50):
        return sum(det[m+'/'+k].get(name,[0])[0]>=threshold for name in names(k))
    def metrics(m,k):
        r=scores[m,k]
        return [r['rank']==1,r['align'],r['aesthetic'],scores[m,k[:-1]+'0']['seed_distance'],found(m,k)]
    def choice(m,k):
        a=scores[m,k]['margin']
        return float(a>0)+.5*float(a==0)
    comparisons=[('plane','frames'),('light','frames'),('stage','frames'),('world','frames'),
                 ('world','light'),('world','stage'),('world','reference')]
    for name,inds in [('pairs',range(32)),('random',range(32,72)),('lighting',range(72,88)),
                      ('open',range(88,96)),('unpaired',range(32,96)),('all',range(96))]:
        take=[f'{i:02d}-{j}' for i in inds for j in (0,1)]
        g=out['groups'][name]=dict(n=len(take),requested=sum(len(names(k)) for k in take))
        matrix={}
        fields=['retrieval','align','aesthetic','diversity','detected_per_image']
        for m in methods:
            a=np.asarray([metrics(m,k) for k in take])
            g[m]=dict(zip(fields,a.mean(0).tolist()))
            g[m].update(correct=int(a[:,0].sum()),unique=len({hashes[m+'/'+k] for k in take}),
                 detection_counts=[sum(found(m,k,t) for k in take) for t in (.3,.5,.7)],
                 changed=sum(hashes[m+'/'+k]!=hashes['frames/'+k] for k in take))
            if name=='pairs':
                hits=np.asarray([choice(m,k) for k in take])
                a=np.column_stack((a,hits))
                g[m].update(two_way=float(hits.mean()),ties=sum(scores[m,k]['margin']==0 for k in take),
                    both=int(np.all(hits.reshape(16,2,2)==1,axis=1).sum()))
                def photo(i,j):return photos[f'{m}/{i:02d}-{j}.png']
                def order(start,attr,sign):
                    return np.array([sign*(photo(i,j)[attr]-photo(i+1,j)[attr])
                        for i in range(start,32,4) for j in range(2)])
                y=order(0,'luma',1)
                c=order(2,'chroma',-1)
                g[m]['photometry']=dict(day_brighter=int((y>0).sum()),mean_luma_gap=float(y.mean()),
                    dusk_warmer=int((c>0).sum()),mean_red_minus_blue_gap=float(c.mean()))
            matrix[m]=a.reshape(-1,2,a.shape[1]).mean(1)
        if name=='pairs':fields.append('two_way')
        for m,b in comparisons:
            g[m+'_minus_'+b]={f:summary(x,name) for f,x in zip(fields,(matrix[m]-matrix[b]).T)}
        print(name,[g[m]['correct'] for m in methods])
    wlist=[program('world',k)['world'] for k in keys]
    anchors=[a for w in wlist for a in w['contacts']]
    out['projection']=dict(anchors=len(anchors),active=sum(a['active'] for a in anchors),
         images_with_cast=sum(any(a['active'] for a in w['contacts']) for w in wlist),
         reflection=sum(bool(a.get('reflected')) for a in anchors),
         occluders=sum('occluder' in a for a in anchors),
         horizon_changed=sum(round(w['originalLine'])!=w['line'] for w in wlist),
         median_abs_move=float(np.median([abs(round(w['originalLine'])-w['line']) for w in wlist])))
    for k in keys[:64]:
        assert scores['reference',k].get('margin') is not None
    out['same_pair_content']=sum(objs('world',f'{i:02d}-{j}')==objs('world',f'{i+1:02d}-{j}')
             for i in range(0,32,2) for j in (0,1))
    out['memory_bytes']=dict(world=max(r['rss'] for (m,k),r in plans.items() if m=='world'),
             reference=max(r['rss_kb'] for r in reference)*1024,cuda=max(r['peak_gpu'] for r in reference))
    out['timing_ms']={}
    for m,file in [('reference','reference_ms'),('world','export_ms')]:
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
