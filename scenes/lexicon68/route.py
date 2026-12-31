"""Verify every abstention against real rendered outputs, summarize from frozen scores."""
from report import read,interval
from pathlib import Path
from plan import sha,save
from selective import Selective,accept
from stream import encode
import numpy as np,sys

def rerender():
    e=Selective()
    routes={}
    for g in ['fresh','natural','focus']:
        ps=read('holdout' if g=='fresh' else g)
        plans={m:read(g+'_'+m) for m in ['vista','lexicon']}
        r=routes[g]={}
        for k,base in plans['lexicon'].items():
            q=ps[int(k[:2])]
            p=e.plan(q['text'],q['seeds'][int(k[-1])])
            choice='lexicon' if all(map(accept,base['bindings'])) else 'vista'
            assert p['query']==plans[choice][k]['query']
            assert sha(encode(e.render(p)))==plans[choice][k]['sha']
            r[k]=choice
        print(g,len(r),'exact',flush=True)
    save('routes',routes)
def report():
    out={}
    for g,route in read('routes').items():
        full=read(g+'_lexicon')
        ranks={(v['method'],v['key']):v['rank'] for v in read(g+'_scores')}
        boxes=read(g+'_boxes')
        ids=sorted(route)
        rg=out[g]={}
        for m in ['vista','ancestry','caption','lexicon','selective','reference']:
            def arm(k):return route[k] if m=='selective' else m
            active=[k for k in ids if full[k]['bindings']]
            delta=[int(ranks[arm(k),k]==1)-int(ranks['vista',k]==1) for k in ids]
            paired=interval(delta,np.array([int(k[:2]) for k in ids]),g!='focus',24 if g=='natural' else 48)
            rg[m]=dict(hits=sum(ranks[arm(k),k]==1 for k in ids),
              changed_subset=len(active),subset_hits=sum(ranks[arm(k),k]==1 for k in active),
              wins=delta.count(1),losses=delta.count(-1),delta=paired,
              detected=sum(all(s>=.5 for s,_ in boxes[arm(k)+'/'+k].values()) for k in ids if 'vista/'+k in boxes))
        rg['abstained']=sum(m=='vista' for m in route.values())
    save('routing',out)
    print('ROUTED')
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:rerender()
