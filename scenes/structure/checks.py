"""Recompute part localization, controls, source overlap and timed PNG audit."""
from build import packed
from analyze import ci
from pathlib import Path
from PIL import Image
import numpy as np
import json,base64,io,gzip

def mask(m):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(m['labels']))))
def read(p):return json.loads(Path(p).read_text())

def main():
    out={}
    with packed('checkpoint') as f:
        atlas=json.load(f.extractfile('atlas_parts.json'))
        refs=json.load(f.extractfile('source_info.json'))
    sources={v['image_id'] for v in refs.values()}
    anchors={r['image'] for rows in atlas.values() for r in rows}
    with packed('../views/checkpoint') as f:
        earlier={v['image_id'] for v in json.load(f.extractfile('credits.json')).values()}
    assert not anchors&(sources|earlier)
    assert all(v['license'] in [4,5] for v in refs.values())
    out['source_images']=dict(layouts=len(anchors),disjoint_donors=len(sources),
        earlier_overlap=len(sources&earlier),records=len(refs),named=sum('author' in v for v in refs.values()))
    with packed('archive') as f:
        def parse(k):return json.load(f.extractfile(k))
        def logs(k):return [json.loads(r) for r in f.extractfile(k)]
        def hashes(k):return {path:h for h,path in (s.decode().split() for s in f.extractfile(k))}
        h=hashes('hashes.txt')
        ch=hashes('colors/hashes.txt')
        scores={(r['method'],r['key']):r for r in parse('colors/scores.json')}
        plans={(r['method'],r['key']):r['program'] for r in logs('colors/traces.jsonl')}
        results=parse('validation.json')
    test=results['rows'];names=sorted(results['sizes'])
    assert len(test)==len({r['id'] for r in test}) and len(names)==23
    out['validation']=dict(n=len(test),images=len({r['image'] for r in test}),train=sum(v[0] for v in results['sizes'].values()))
    by={k:np.array([np.mean([r[k] for r in test if r['name']==name]) for name in names]) for k in ['nearest','aligned','consensus']}
    for k,x in by.items():
        out['validation'][k]=dict(instance=np.mean([r[k] for r in test]),category=ci(x))
    for k in ['nearest','aligned']:
        out['validation']['over_'+k]=ci(by['consensus']-by[k])
    out['validation']['categories_won']=int(np.sum(by['consensus']>by['aligned']))
    out['validation']['classes']={n:{k:x[i] for k,x in by.items()} for i,n in enumerate(names)}
    assert len(scores)==len(ch)==144 and len(plans)==96
    prompts=read('colors/prompts.json')
    for m in ['predicted','annotated','reference']:
        margins=[]; changed=0;both=one=0;ious=[];localized=0; details=[]
        for i in range(0,24,2):
            a,b=prompts[i:i+2]
            assert a['seeds']==b['seeds']
            for j in range(2):
                x,y=f'{i:02d}-{j}',f'{i+1:02d}-{j}'
                p,q=scores[m,x],scores[m,y]
                margins.append([p['margin'],q['margin']])
                changed+=int(ch[f'out/{m}/{x}.png']!=ch[f'out/{m}/{y}.png'])
                if m=='reference':continue
                r,s=plans[m,x],plans[m,y]
                assert r['setting']==s['setting']
                def info(p):
                    return [(z['name'],z['box'],z.get('form'),z.get('parts',{}).get('uses')) for z in p['objects']]
                assert info(r)==info(s)
                obj=next((o for o in r['objects'] if o['name']==a['name'] and 'parts' in o),None)
                scores0=[];hits=0
                if obj:
                    t=atlas[a['name']][obj['form']['view']]
                    truth=t['annotated'];est=t[obj['parts']['source']]
                    z=mask(est);gt=mask(truth)
                    for name,color in zip(a['parts'],a['colors']):
                        selected=next((v['id'] for v in obj['parts']['choices'] if v['color']==color and v['name']==name),-1)
                        actual=next((v['id'] for v in truth['rows'] if v['name']==name),-1)
                        hits+=int(selected>0)
                        u,v=z==selected,gt==actual
                        scores0.append(float((u&v).sum()/max(1,(u|v).sum())))
                else:scores0=[0.,0.]
                both+=int(hits==2);one+=int(hits>0)
                localized+=int(min(scores0)>=.5)
                ious.extend(scores0)
                details.append(dict(key=x,name=a['name'],targets=a['parts'],iou=scores0))
        margins=np.array(margins)
        out[m]=dict(n=24,changed=changed,joint=int(np.sum(np.all(margins>0,1))),
           assignment=int((margins.sum(1)>0).sum()),mean_margin=ci(margins.reshape(12,4).mean(1)))
        if m!='reference':out[m].update(both=both,any=one,localized_both=localized,mean_iou=float(np.mean(ious)),details=details)
    for name,file in [('predicted','export_ms.json'),('reference','reference_ms.json')]:
        logs=read(file)
        assert len(logs)==128 and set(logs)=={k for k in h if k.startswith(name+'/')}
        out[name]['ms']=dict(zip(('median','p95'),np.percentile(list(logs.values()),[50,95]).tolist()))
    Path('checks.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in out.items():print(k,{a:b for a,b in v.items() if a not in ['classes','details']})
if __name__=='__main__':main()
