"""Post hoc appearance-selection comparison on the two interaction sets."""
from report import interval,read
from pathlib import Path
import json,numpy as np

def analyze(g):
    prompts=read(g)
    f=read(g+'_free')
    old=read(g+'_pivot')
    independent=read(g+'_straight')
    keys=sorted(f)
    assert len(keys)==2*len(prompts)
    extra=read('extra/'+g+'_hashes')['free']
    for key in keys:
        v=f[key]
        assert v['sha']==extra[key][0]
        assert v['seed']==old[key]['seed']==independent[key]['seed']==prompts[int(key[:2])]['seeds'][int(key[3])]
        if v.get('borrowed'):
            body,q=v['layers']
            assert body['person']==old[key]['layers'][0]['person'] and body['source']==old[key]['layers'][0]['source']
            assert not {body['source'],body['geometry'],q['geometry']}.intersection(q['images'])
            match=next(w for w in independent[key]['layers'] if w['kind']==q['kind'])
            for field in ('images','donors','share'):assert q[field]==match[field]
        else:assert v['sha']==old[key]['sha']
    scores={(r['method'],r['key']):r for root in ('','extra/') for r in read(root+g+'_scores')}
    boxes={k:v for root in ('','extra/') for k,v in read(root+g+'_boxes').items()}
    out=dict(borrowed=sum(r.get('borrowed',False) for r in f.values()),n=len(keys),arms={},paired={})
    values={}
    groups=np.arange(len(keys))//2
    if g=='focus':
        labels=[p['props'][0] for p in prompts[::2]]
        clusters=np.repeat(np.unique(labels,return_inverse=True)[1],2)
    for m in ('straight','pivot','free','reference'):
        a=[scores[m,k] for k in keys]
        det=[boxes[m+'/'+k] for k in keys]
        for k,row in zip(keys,det):assert set(row)=={'person',*prompts[int(k[:2])]['props']}
        vals=values[m]=dict(hit=np.array([s['rank']==1 for s in a],float),
               all_classes=np.array([min(t[0] for t in v.values())>=.5 for v in det],float),
               props=np.array([min(t[0] for k,t in v.items() if k!='person')>=.5 for v in det],float))
        if g=='focus':
            margin=np.array([r['action_margin'] for r in a]).reshape(-1,2,2).sum(1).ravel()
            vals['assignment']=(np.sign(margin)+1)/2
        out['arms'][m]={k:float(v.sum()) for k,v in vals.items()}
    for other in ('pivot','straight','reference'):
        out['paired'][other]={}
        for field,x in values['free'].items():
            ix=(clusters if field=='assignment' else groups//2) if g=='focus' else groups
            out['paired'][other][field]=interval(x-values[other][field],ix)
    out['free_ms']=np.percentile([r['ms'] for r in f.values()],[50,95]).round(3).tolist()
    return out

if __name__=='__main__':
    obj={g:analyze(g) for g in ['focus','natural']}
    Path('follow.json').write_text(json.dumps(obj,indent=2)+'\n')
    for g,v in obj.items():print(g,v['arms'])
    print('FOLLOWED')
