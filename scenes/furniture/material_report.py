"""Compare alpha and material changes on the same 160 furniture draws."""
import json
from pathlib import Path
import numpy as np
from build import packed
from analyze import summary

def load(folder):
    with packed(folder+'archive') as ar:
        pred=json.load(ar.extractfile('detections.json'))
        scores={(r['method'],r['key']):r for r in json.load(ar.extractfile('scores.json'))}
        traces={(r['method'],r['key']):r['program'] for r in map(json.loads,ar.extractfile('traces.jsonl'))}
        hashes={f:h for h,f in (line.decode().split() for line in ar.extractfile('hashes.txt'))}
    return pred,scores,traces,hashes

def main():
    labels=json.loads(Path('prompts.json').read_text())
    base=load('')
    extra=load('materials/')
    assert len(extra[0])==len(extra[1])==768 and len(extra[2])==576
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    for k in keys:
        f='reference/'+k+'.png'
        assert base[3][f]==extra[3][f]
        def signature(p):return [(o['name'],o['box'],o['depth']) for o in p['objects']]
        for m in ('block','flat','transfer'):
            assert signature(base[2]['contact',k])==signature(extra[2][m,k])
            if not base[2]['fitted',k]['furniture']['enabled']:
                assert base[3]['contact/'+k+'.png']==extra[3][m+'/'+k+'.png']
    out={'draws':160,'same_layout':len(keys)}
    metrics={}
    for m in ['contact','flat','block','transfer','fitted','solid','reference']:
        det,scores,plans,hashes=extra if m in ['flat','block','transfer'] else base
        data=[]
        for k in keys[:160]:
            g=labels[int(k[:2])]['group']
            name=m+'/'+k
            r=scores[m,k]
            data.append([det[name].get(g,[0])[0]>=.50,r['rank']==1,r['aesthetic']])
        x=np.array(data)
        metrics[m]=x.reshape(-1,2,3).mean(1)
        out[m]=dict(detected=int(x[:,0].sum()),top1=int(x[:,1].sum()),aesthetic=float(x[:,2].mean()),
            by_category=x[:,0].reshape(5,32).sum(1).astype(int).tolist())
    out['changes']={}
    for left,right in [('flat','contact'),('block','flat'),('transfer','contact'),('transfer','block'),('fitted','block')]:
        out['changes'][left+'_minus_'+right]={f:summary(v) for f,v in
             zip(['detect','top1','aesthetic'],(metrics[left]-metrics[right]).T)}
    fields=[o['materialControl'] for k in keys[:160] for o in extra[2]['transfer',k]['objects'] if 'materialControl' in o]
    out['mean_extended_share']=float(np.mean([o['filled']/o['visible'] for o in fields]))
    Path('materials.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
