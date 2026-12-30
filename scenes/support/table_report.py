"""Paired diagnostic for a procedural surface using the existing prompts and reference."""
import json
from pathlib import Path
from build import packed
from analyze import summary
import numpy as np

def test(prefix):
    labels=json.loads(Path(prefix+'prompts.json').read_text())
    with packed(prefix+'archive') as archive:
        base=json.load(archive.extractfile('detections.json'))
        scores=json.load(archive.extractfile('scores.json'))
        masks=json.load(archive.extractfile('contacts.json'))
        plans={r['key']:r['program'] for r in map(json.loads,archive.extractfile('traces.jsonl')) if r['method']=='contact'}
        hashes={k:h for h,k in (row.decode().split() for row in archive.extractfile('hashes.txt'))}
    with packed('tables/'+prefix+'archive') as archive:
        for r in map(json.loads,archive.extractfile('traces.jsonl')):
            old=plans[r['key']]['objects']
            new=r['program']['objects']
            assert [o['name'] for o in old]==[o['name'] for o in new]
            if r['method']=='solid':
                assert [o['box'] for o in old]==[o['box'] for o in new]
            if not any(o['name']=='dining table' for o in old):
                assert hashes['contact/'+r['key']+'.png']==r['sha256']
        for obj,name in [(base,'detections'),(masks,'contacts')]:
            obj.update({k:v for k,v in json.load(archive.extractfile(name+'.json')).items() if not k.startswith('reference/')})
        scores.extend(r for r in json.load(archive.extractfile('scores.json')) if r['method']!='reference')
    d={(r['method'],r['key']):r for r in scores}
    result={}
    for group in (['on','all'] if prefix else ['on','beside','all']):
        selected=[i for i,p in enumerate(labels) if group=='all' or
                  (p.get('target')=='dining table' and p.get('relation')==group)]
        keys=[f'{i:02d}-{j}' for i in selected for j in range(2)]
        out={'draws':len(keys),'planned':sum(any(o['name']=='dining table' for o in plans[k]['objects']) for k in keys)}
        indicators={}
        for m in ('contact','solid','seat','reference'):
            data=[d[m,k] for k in keys]
            w={'top1':sum(r['rank']==1 for r in data),'aesthetic':float(np.mean([r['aesthetic'] for r in data])),
               'seed_distance':float(np.mean([r['seed_distance'] for r in data if r['key'].endswith('0')]))}
            if group!='all':
                hits=[]
                for k in keys:
                    pred=base[m+'/'+k]
                    obj=labels[int(k[:2])]['label']
                    a,b=[pred.get(n,[0])[0]>=.5 for n in (obj,'dining table')]
                    c=masks[m+'/'+k]
                    hits.append([a,b,a and b,bool(a and b and c and c['above'] and c['overlap']<.5 and c['close'][1]>=.1)])
                indicators[m]=np.array(hits).reshape(-1,2,4).mean(1)
                w.update(dict(zip(['subject','table','both','contact_proxy'],np.sum(hits,axis=0).tolist())))
            out[m]=w
        if indicators:
            for m in ('solid','seat'):
                delta=indicators[m]-indicators['contact']
                out[m+'_delta']={n:summary(x) for n,x in zip(['subject','table','both','contact_proxy'],delta.T)}
        result[group]=out
    return result

if __name__=='__main__':
    print(json.dumps(dict(main=test(''),observed=test('observed/')),indent=2))
