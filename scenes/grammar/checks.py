"""Audit placement, source separation, timing and axis swaps."""
import gzip,json
from pathlib import Path
import numpy as np
from build import packed
from analyze import ci,target

def main():
    with packed('archive') as f:
        h={file:v for v,file in (line.decode().split() for line in f.extractfile('hashes.txt'))}
        detections=json.load(f.extractfile('detections.json'))
        traces={(r['method'],r['key']):r['program'] for r in map(json.loads,f.extractfile('traces.jsonl'))}
    times={}
    for name,file in [('grammar','export_ms.json'),('reference','reference_ms.json')]:
        logs=json.loads(Path(file).read_text())
        assert len(logs)==128 and set(logs)=={k for k in h if k.startswith(name+'/')}
        times[name]=dict(zip(('median','p95'),np.percentile(list(logs.values()),[50,95]).tolist()))
    with packed('checkpoint') as f:
        geom,train,val=[json.load(f.extractfile(k+'.json')) for k in ('geometry','train','val')]
    with packed('../views/checkpoint') as f:
        credits=json.load(f.extractfile('credits.json'))
    def photos(group):return {r['image'] for rows in group.values() for r in rows}
    prompts=json.loads(Path('prompts.json').read_text())
    prior={r['image_id'] for r in credits.values()}
    assert not photos(train)&prior and not photos(val)&{p['image'] for p in prompts[32:]}
    assert not photos(val)&(prior|photos(train))
    ids={r['key']:{credits[k]['image_id'] for k in r['sources']} for group in geom.values() for r in group}
    clean=set()
    for group in geom.values():
        for r in group:
            if all(not ids[r['key']]&ids[q['key']] for q in group if r!=q):
                clean.add(r['key'])
    with gzip.open('costs.json.gz') as f:costs=json.load(f)
    def compare(rows):
        names=sorted({r['block'][0] for r in rows})
        def gap(a,b):
            return ci(np.array([np.mean([r[a]-r[b] for r in rows if r['block'][0]==name]) for name in names]))
        return dict(n=len(rows),classes=len(names),block_mean={k:np.mean([r[k] for r in rows]) for k in
            ('global','fixed','trees','regularized','oracle')},class_mean_vs_fixed=gap('regularized','fixed'),
            class_mean_vs_global=gap('regularized','global'))
    result=dict(export_ms=times,images=dict(credits=len(prior),train=len(photos(train)),val=len(photos(val))),
        clean_views=len(clean),all_blocks=compare(costs),separate=compare([r for r in costs if r['block'][1] in clean]))
    with gzip.open('isolated_scores.json.gz') as f:iso=json.load(f)
    def usage(rows):
        def share(r):return max(r['uses'].values())/sum(r['uses'].values())
        def shifted(r):return any(t['area'] and (t['dx'] or t['dy']) for t in r['tiles'])
        return dict(n=len(rows),shapes=len({r['shape'] for r in rows}),
            mixed=sum(len(r['uses'])>1 for r in rows),shifted=sum(shifted(r) for r in rows),
            dominant_mean=float(np.mean([share(r) for r in rows])),distinct_sources=len(set().union(*(r['uses'] for r in rows))),
            unchanged=sum(not shifted(r) and list(r['uses'])==[r['near']] for r in rows))
    for m in ['nearest','local','fixed','grammar']:
        result[m]=dict(isolated=usage([r['layout'] for r in iso if r['method']==m]),
              scenes=usage([o['glyph']['placement'] for (name,k),p in traces.items() if name==m for o in p['objects'] if 'glyph' in o]))
    with gzip.open('axis.json.gz') as f:swaps=json.load(f)
    alt=json.loads(Path('axis_detections.json').read_text())
    assert len(alt)==len(swaps)==64
    axis={}
    for n,r in enumerate(swaps):
        k=r['key'];p=prompts[n//2]
        assert k==f'{n//2:02d}-{n%2}' and r['seed']==p['seeds'][n%2] and p['expected']==r['expected']
        for q,program,d in ((p,traces['grammar',k],detections),(r,r['program'],alt)):
            label='horizontal' if q['relation'] in ('left','right') else 'vertical'
            z=axis.setdefault(label,[])
            centers={name:((x+u)/2,(y+v)/2) for name,(score,x,y,u,v) in d['grammar/'+k].items() if score>=.5}
            planned={o['name']:(o['box'][0]+o['box'][2]/2,o['box'][1]+o['box'][3]/2) for o in program['objects']}
            z.append([int(target(q,centers)=='success'),sum(t in centers for t in q['expected']),
                      int(target(q,planned)=='success')])
    a,b=(np.array(axis[label]) for label in ('horizontal','vertical'))
    result['axis']={label:dict(correct=sum(x[0] for x in rows),subjects=sum(x[1] for x in rows),planned=sum(x[2] for x in rows),
        by_set=[sum(x[0] for x in rows[j:j+32]) for j in (0,32)]) for label,rows in axis.items()}
    result['horizontal_minus_vertical']=ci((a-b)[:,0].reshape(16,4).mean(1))
    Path('checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
