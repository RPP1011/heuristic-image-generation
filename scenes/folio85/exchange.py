"""Swap one object, locking every other layer, the placement and the observed light."""
import copy,json,sys
from pathlib import Path
from plan import read,sha,save
import numpy as np

def render():
    from folio import engine,canonical,excluded
    from framing import move
    from stream import encode
    e=engine('folio')
    dest=Path('exchange/focus/swap');dest.mkdir(parents=True,exist_ok=True)
    ps=read('focus');h=read('focus_hashes')['folio']
    rows={}
    for i in range(0,len(ps),2):
        assert ps[i]['seeds']==ps[i+1]['seeds']
        for j,seed in enumerate(ps[i]['seeds']):
            first=e.plan(ps[i]['text'],seed)
            key=f'{i:02d}-{j}';other=f'{i+1:02d}-{j}'
            def target(p,name):
                matches=[t for t,l in enumerate(p['layers']) if canonical(l['kind'])==name]
                assert len(matches)==1,(key,name,matches)
                return matches[0]
            t=target(first,ps[i]['subject'])
            q=copy.deepcopy(first)
            old=q['layers'][t]
            bg={v['id'] for v in q['backdrop']['sources']}
            for attempt in range(20):
                source=e.plan(ps[i+1]['text'],(seed+attempt)%2**31)
                u=target(source,ps[i+1]['subject'])
                prop=source['layers'][u]
                if not bg.intersection(prop['images']):break
            else:raise RuntimeError(key)
            assert 'figure' not in prop and 'figure' not in old
            prop.pop('light85',None)
            if 'light85' in old:prop['light85']=old['light85']
            move(prop,[old[k] for k in ['x','y','extent']])
            q['layers'][t]=prop
            assert q['backdrop']==first['backdrop'] and bg.isdisjoint(excluded(q))
            assert all(l==r for n,(l,r) in enumerate(zip(q['layers'],first['layers'])) if n!=t)
            for k,p in [(key,first),(other,q)]:
                buf=encode(e.render(p));digest=sha(buf)
                if k==key:assert digest==h[key][0]
                else:assert digest!=h[key][0]
                (dest/(k+'.png')).write_bytes(buf)
                rows[k]=dict(sha=digest,slot=t,seed=seed,kind=p['layers'][t]['kind'],donors=p['layers'][t]['donors'],
                    scene=sorted(bg),images=p['layers'][t]['images'],attempt=attempt if k==other else 0)
    save('exchange_rows',rows)
    save('exchange/focus_hashes',{'swap':{k:[v['sha'],0] for k,v in rows.items()}})
    Path('exchange/focus.json').write_bytes(Path('focus.json').read_bytes())
    print('SWAPS',len(rows),sum(x['attempt'] for x in rows.values()))

def report():
    from manifest import METHODS
    from report import interval
    ps=read('focus')
    scores={(q['method'],q['key']):q['action_margin'] for q in read('focus_scores')+read('exchange_scores')}
    boxes=read('focus_boxes');boxes.update(read('exchange_boxes'))
    out={};metrics={}
    for m in METHODS+['swap']:
        trials=[]
        for i in range(0,64,2):
            for seed in (0,1):
                keys=[f'{i+n:02d}-{seed}' for n in (0,1)]
                a,b=[scores[m,k] for k in keys]
                hit=[boxes[m+'/'+k][ps[i+n]['subject']][0]>=.5 for n,k in enumerate(keys)]
                leak=[boxes[m+'/'+k][ps[i+1-n]['subject']][0]>=.5 for n,k in enumerate(keys)]
                correct=all(hit) and not any(leak)
                prefer=a>0 and b>0
                trials.append([1 if a+b>1e-6 else .5 if a+b>=-1e-6 else 0,prefer,all(hit),any(leak),correct,prefer and correct,(a+b)/2])
        metrics[m]=dict(zip(['assignment','prefer','detected','conflict','exclusive','strict','margin'],np.array(trials).T))
        out[m]={k:round(float(v.mean() if k=='margin' else v.sum()),6) for k,v in metrics[m].items()}
        print(m,out[m])
    for m,n in [('cast','ground'),('folio','cast'),('folio','stage'),('folio','reference'),('swap','folio')]:
        out[m+'_minus_'+n]={k:interval(v-metrics[n][k],np.repeat(np.arange(32),2)) for k,v in metrics[m].items()}
    save('exchange',out)
if __name__=='__main__':dict(render=render,report=report)[sys.argv[1]]()
