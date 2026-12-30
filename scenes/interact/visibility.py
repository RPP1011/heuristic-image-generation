"""Report the exploratory arm independently, preserving the original main report."""
from build import packed
from analyze import ci,boxes
import json,numpy as np
from pathlib import Path

def main():
    with packed('extra') as ar:
        scores={r['key']:r for r in json.load(ar.extractfile('scores.json')) if r['method']=='frame'}
        det=json.load(ar.extractfile('detections.json'))
        traces={r['key']:r for r in map(json.loads,ar.extractfile('traces.jsonl'))}
    with packed('archive') as ar:
        base={r['key']:r for r in map(json.loads,ar.extractfile('traces.jsonl')) if r['method']=='snap'}
        hashes={k:h for h,k in (line.decode().split() for line in ar.extractfile('hashes.txt'))}
        old={r['key']:r for r in json.load(ar.extractfile('scores.json')) if r['method']=='snap'}
        prev=json.load(ar.extractfile('detections.json'))
    prompts=json.loads(Path('prompts.json').read_text())
    assert len(scores)==len(traces)==len(base)==128
    vis=[];diff=[];changed=[];paired=[];geom=[]
    for k,r in sorted(traces.items()):
        a=base[k]['program']
        b=r['program']
        op=b['interaction']
        assert a['setting']==b['setting']
        assert [(o['ids'],o.get('pose')) for o in a['objects']]==[(o['ids'],o.get('pose')) for o in b['objects']]
        same=hashes['snap/'+k+'.png']==r['sha256']
        if op['active']:
            t=op['target']
            assert a['interaction']['id']==op['id']
            v=op['visibility']
            vis.append(v)
            if v['factor']==1 and not v['swap']:assert same
        else:assert same
        if not same:changed.append(k)
        diff.append([int(s['rank']==1) for s in (old[k],scores[k])])
        p=prompts[int(k[:2])]
        if 'name' in p:
            names=['person',p['name']]
            paired.append([[int(d.get(n,[0])[0]>=.5) for n in names] for d in [prev['snap/'+k],det['frame/'+k]]])
            if op['active'] and op['name']==p['name']:
                target=boxes(p['person'],p['prop'])
                geom.append([float(abs(boxes(g['objects'][op['person']]['box'],g['objects'][op['target']]['box'])-target).mean()) for g in (a,b)])
    top=np.array(diff)
    both=np.array(paired).prod(2)
    result=dict(changed=len(changed),enlarged=sum(v['factor']>1 for v in vis),reordered=sum(v['swap'] for v in vis),
        visibility={j:[float(np.mean([v[s][j] for v in vis])) for s in ('before','after')] for j in ('prop','person','area')},
        random=int(top[:64,1].sum()),interaction=int(top[64:,1].sum()),overall=int(top[:,1].sum()),
        top_difference=ci((top[:,1]-top[:,0]).reshape(-1,2).mean(1)),detected=np.array(paired)[:,1].sum(0).tolist(),
        both=both.sum(0).tolist(),presence_difference=ci((both[:,1]-both[:,0]).reshape(-1,2).mean(1)),
        layout_draws=len(geom),box_error=np.mean(geom,axis=0).tolist(),
        unique=len({r['sha256'] for r in traces.values()}),
        **{s:float(np.mean([x[s] for x in scores.values() if s in x])) for s in ('align','aesthetic','seed_distance')})
    Path('visibility.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
