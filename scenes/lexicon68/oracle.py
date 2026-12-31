"""Diagnostic only. Inject an annotation or a deliberately mismatched class."""
from vista import Vista
from plan import read,save,sha
from stream import encode
from pathlib import Path
import random,sys
from report import interval
import numpy as np

def additions(ps):
    ids=list(range(len(ps)));rng=random.Random(682252)
    for _ in range(5000):
        rng.shuffle(ids)
        if all(p['pair']!=ps[j]['pair'] for p,j in zip(ps,ids)):return ids.copy()
    raise AssertionError('no derangement')
def render(m):
    e=Vista()
    ps=read('focus');ids=additions(ps)
    folder=Path('oracle/focus',m);folder.mkdir(parents=True,exist_ok=True)
    rows={}
    for i,p in enumerate(ps):
        c=ps[i if m=='hint' else ids[i]]['pair'][0]
        text=p['text'].strip()+' with a '+c
        for j,seed in enumerate(p['seeds']):
            key=f'{i:02d}-{j}'
            program=e.plan(text,seed)
            data=encode(e.render(program))
            (folder/(key+'.png')).write_bytes(data)
            rows[key]=dict(sha=sha(data),seed=seed,added=c,kinds=[l['kind'] for l in program['layers']])
    save('oracle/'+m,rows)
    print(m,len(rows))
def join():
    ps=read('focus');save('oracle/focus',ps)
    maps={}
    for m in ['hint','wrong']:
        rows=read('oracle/'+m)
        assert len(rows)==2*len(ps)
        maps[m]={}
        for k,r in rows.items():
            q=ps[int(k[:2])]
            assert q['seeds'][int(k[-1])]==r['seed'] and (q['pair'][0]==r['added'])==(m=='hint')
            b=Path('oracle/focus',m,k+'.png').read_bytes()
            assert sha(b)==r['sha'] and b[16:24]==(1024).to_bytes(4,'big')*2
            maps[m][k]=[r['sha'],0]
    save('oracle/focus_hashes',maps)
def report():
    ps=read('focus')
    boxes={**read('focus_boxes'),**read('oracle/focus_boxes')}
    rows={(v['method'],v['key']):v for d in ['','oracle/'] for v in read(d+'focus_scores')}
    ids=[f'{i:02d}-{j}' for i in range(len(ps)) for j in [0,1]]
    stats={};out={}
    for m in ['vista','lexicon','hint','wrong','reference']:
        hits=np.array([int(rows[m,k]['rank']==1) for k in ids])
        align=np.array([rows[m,k]['align'] for k in ids])
        detected=np.array([int(next(iter(boxes[m+'/'+k].values()))[0]>=.5) for k in ids])
        stats[m]=dict(hits=hits,detected=detected,alignment=align)
        out[m]=dict(hits=int(hits.sum()),detected=int(detected.sum()),alignment=round(float(align.mean()),6))
        if m in ('hint','wrong'):
            out[m]['injected_in_plan']=sum(r['added'] in r['kinds'] for r in read('oracle/'+m).values())
    for m in ('vista','wrong','lexicon'):
        out['hint_minus_'+m]={k:interval(v-stats[m][k],np.arange(len(ids))//2) for k,v in stats['hint'].items()}
    save('oracle_results',out)
    print(out)
if __name__=='__main__':
    task=sys.argv[1]
    if task=='join':join()
    elif task=='report':report()
    else:
        assert task in ('hint','wrong')
        render(task)
