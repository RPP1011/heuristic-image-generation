"""Aggregate the second, separate challenge. No refitting or method selection."""
from report import read,interval
from pathlib import Path
import numpy as np,json
def compare():
    rows=read('confirm')
    scores=read('confirm_scores')
    h=read('confirm_hashes')
    vs={(s['method'],s['key']):s for s in scores}
    assert len(vs)==len(scores)==384
    out={};v={}
    for m in ['guided','scoped','bound','link','space','reference']:
        ref=m=='reference'
        if ref:
            lines=Path('confirm.jsonl').read_text().splitlines()
            logs={f'{i//2:02d}-{i%2}':json.loads(t) for i,t in enumerate(lines)}
        else:logs=read('confirm_'+m)
        keys=sorted(h[m])
        assert len(keys)==len(logs)==64
        for k in keys:
            assert h[m][k][0]==logs[k]['sha'] and logs[k]['seed']==rows[int(k[:2])]['seeds'][int(k[-1])]
        r=[vs[m,k] for k in keys]
        t=v[m]=dict(hit=np.array([int(s['rank']==1) for s in r]),align=np.array([s['align'] for s in r]),
            aesthetic=np.array([s['aesthetic'] for s in r]),diversity=np.array([s['seed_distance'] for s in r[::2]]))
        choices=[]
        for k in keys:
            i=int(k[:2])
            if i%2:continue
            b=f'{i+1:02d}'+k[2:]
            delta=(vs[m,k]['action_margin']+vs[m,b]['action_margin'])/2
            if h[m][k]==h[m][b]:delta=0.
            choices.append(int(delta>1.e-6)+.5*int(abs(delta)<=1.e-6))
        t['match']=np.array(choices)
        times=[z['seconds']*1000 if ref else z['ms'] for z in logs.values()]
        result=out[m]=dict(hits=int(t['hit'].sum()),wins=sum(choices),ties=choices.count(.5),action=sum(choices[:16]),
            support=sum(choices[16:]),align=float(t['align'].mean()),aesthetic=float(t['aesthetic'].mean()),
            diversity=float(t['diversity'].mean()),ms=np.percentile(times,[50,95]).round(2).tolist(),
            unique=len({z['sha'] for z in logs.values()}),rss=max(z['rss_kb']*1024 if ref else z['rss'] for z in logs.values()),
            gpu=max(z.get('peak_gpu',0) for z in logs.values()))
        if not ref:
            result.update(placed=sum(bool(q.get('operator')) for q in logs.values()),
                          drawings=len({l['donors'][1] for q in logs.values() for l in q['layers']}))
        print(m,result['hits'],result['wins'],result['ties'])
    ci={}
    for a,b in [('link','bound'),('space','link'),('space','bound'),('space','guided'),('space','reference')]:
        ci[a+'_minus_'+b]={k:interval(x-v[b][k],np.repeat(np.arange(16),len(x)//16),True,8) for k,x in v[a].items()}
    return dict(methods=out,paired=ci)
if __name__=='__main__':
    Path('confirm_results.json').write_text(json.dumps(compare(),indent=2)+'\n')
    print('CONFIRMATION')