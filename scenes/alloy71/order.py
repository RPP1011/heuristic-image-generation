"""Test a single change to Joint on non-articulated scenes with two to six props."""
from depth import arrange_depth
from alloy import Alloy
from plan import read,save,sha
from stream import encode
from report import interval
from pathlib import Path
import numpy as np,sys
def generate():
    e=Alloy('joint')
    for g in ('natural','fresh'):
        out=Path('order',g,'depth');out.mkdir(exist_ok=True,parents=True)
        traces={};hashes={}
        plans=read(g+'_joint')
        for row in read(g if g=='natural' else 'holdout'):
            for j,seed in enumerate(row['seeds']):
                k=f"{row['index']:02d}-{j}";old=plans[k]
                f=Path(g,'joint',k+'.png')
                b=f.read_bytes()
                assert sha(b)==old['sha']
                if 2<=len(old['layers'])<=6 and all('figure' not in l for l in old['layers']):
                    p=e.plan(row['text'],seed)
                    assert encode(e.render(p))==b
                    changed=arrange_depth(e.lib,p)
                    if 'depth' in p:
                        traces[k]=p['depth']
                        b=encode(e.render(p))
                        for q,v in zip(p['layers'],old['layers']):
                            assert q['alpha71']==v['alpha'] and all(q[z]==v[z] for z in ['x','y','extent','fusion','donors'])
                        assert (sha(b)!=old['sha'])==changed
                (out/(k+'.png')).write_bytes(b)
                hashes[k]=[sha(b),0]
        save('order/'+g+'_hashes',dict(depth=hashes))
        save('order/'+g+'_changes',traces)
        print(g,len(traces),flush=True)
def report(g):
    z=read('order/'+g+'_changes')
    scores={(q['method'],q['key']):q for q in read(g+'_scores')+read('order/'+g+'_scores')}
    boxes={**read(g+'_boxes'),**read('order/'+g+'_boxes')}
    keys=sorted(read('order/'+g+'_hashes')['depth'])
    active=[k for k in keys if k in z and z[k]['start']!=z[k]['end']]
    eligible=[k for k in keys if 'joint/'+k in boxes]
    def count(m):
        win=lambda k:scores[m,k]['rank']==1
        detect=lambda k:all(a[0]>=.5 for a in boxes[m+'/'+k].values())
        return dict(hits=sum(win(k) for k in keys),detected=sum(detect(k) for k in eligible),
                   affected_hits=sum(win(k) for k in active),
                   affected_detected=sum(detect(k) for k in active if k in eligible))
    out=dict(eligible=len(z),changed=active,changed_eligible=sum(k in eligible for k in active))
    for group,m in [('before','joint'),('after','depth')]:
        worst=[max(v[group]) for v in z.values()]
        out[group]=dict(mean_max=round(float(np.mean(worst)),5),over_half=sum(v>.5 for v in worst),**count(m))
    for k in keys:
        if k not in active:
            assert scores['depth',k]['rank']==scores['joint',k]['rank']
    return out
if __name__=='__main__':
    if '--report' in sys.argv:save('order_summary',{g:report(g) for g in ['natural','fresh']})
    else:generate()
