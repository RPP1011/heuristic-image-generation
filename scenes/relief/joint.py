"""Can the scorer recover the right color while the subject remains identifiable?"""
from pathlib import Path
import json
from build import packed
from analyze import summary,read
import numpy as np
def main():
    with packed('archive') as a:
        scores={(r['method'],r['key']):r for r in json.load(a.extractfile('scores.json'))}
        detections=json.load(a.extractfile('detections.json'))
        plans={(r['method'],r['key']):r['program'] for r in map(json.loads,a.extractfile('traces.jsonl'))}
    prompts=read('prompts')
    targets=read('targets')
    methods=['directed','tone','grain','relief','joint','reference']
    pairs=[i for i in range(0,32,2) if targets[i]['objects']]
    assert all(targets[i]['objects']==targets[i+1]['objects'] for i in range(0,32,2))
    assert all(prompts[i]['seeds']==prompts[i+1]['seeds'] for i in pairs)
    def key(i,j):return f'{i:02d}-{j}'
    def check(m,i,j):
        k=key(i,j)
        d=detections[m+'/'+k]
        visible=all(d.get(t,[0])[0]>=.5 for t in targets[i]['objects'])
        match=scores[m,k]['margin']>0
        return [visible,match,visible and match]
    out={'pair_starts':pairs,'methods':{},'intervals':{}}
    metrics={}
    for m in methods:
        x=np.array([[[check(m,i+u,j) for u in range(2)] for j in range(2)] for i in pairs])
        row=dict(images=int(x.size//3),detected=int(x[...,0].sum()),matched=int(x[...,1].sum()),
                 joint=int(x[...,2].sum()),both_images=int(x[...,2].all(2).sum()))
        out['methods'][m]=row
        metrics[m]=x[...,2].mean((1,2))
    for m,b in [('relief','directed'),('joint','directed'),('joint','relief'),('joint','reference')]:
        out['intervals'][m+'_minus_'+b]=summary(metrics[m]-metrics[b])
    def prog(m,i,j):return plans[m,key(i,j)]
    def layout(i,j):
        return [(o['name'],o['box'],o.get('form',{}).get('view')) for o in prog('joint',i,j)['objects']]
    out['same_layout']=sum(layout(i,j)==layout(i+1,j) for i in pairs for j in range(2))
    print(out['methods'])
    Path('joint.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
