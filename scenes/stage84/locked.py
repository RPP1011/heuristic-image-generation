"""Hold every foreground choice fixed when switching a background."""
from pathlib import Path
import copy,sys,json
from plan import read,save,sha
import numpy as np

def render():
    from stage84 import Stage
    from select84 import index
    from stream import encode
    e=Stage('backdrop')
    out=Path('locked','focus','fixed');out.mkdir(parents=True,exist_ok=True)
    ps=read('focus');hh=read('focus_hashes')
    rows={}
    for i in range(0,len(ps),2):
        for seed,value in enumerate(ps[i]['seeds']):
            p=e.plan(ps[i]['text'],value)
            for j in (0,1):
                k=f'{i+j:02d}-{seed}';q=copy.deepcopy(p)
                q['text']=ps[i+j]['text']
                if j:
                    q['backdrop']=index().select(q)
                    q['backdrop']['lit']=False
                def frozen(v):return json.dumps({a:b for a,b in v.items() if a not in ('text','backdrop')},default=str)
                assert frozen(p)==frozen(q)
                buf=encode(e.render(q));h=sha(buf)
                if not j:assert h==hh['backdrop'][k][0]
                (out/(k+'.png')).write_bytes(buf)
                bg=q['backdrop']
                rows[k]=dict(sha=h,seed=value,ids=[r['id'] for r in bg['sources']],horizon=bg['horizon'])
    save('fixed_rows',rows)
    save('locked/focus_hashes',{'fixed':{k:[r['sha'],0] for k,r in rows.items()}})
    Path('locked/focus.json').write_bytes(Path('focus.json').read_bytes())
    print(len(rows),'fixed scenes')

def report():
    from manifest import METHODS
    from report import interval
    ps=read('focus')
    scores={(r['method'],r['key']):r['action_margin'] for r in read('focus_scores')+read('fixed_scores')}
    boxes=read('focus_boxes')
    boxes.update(read('fixed_boxes'))
    out={};methods=METHODS+['fixed'];metrics={}
    for m in methods:
        rows=[]
        for i in range(0,len(ps),2):
            assert ps[i]['seeds']==ps[i+1]['seeds'] and ps[i]['pair']==ps[i+1]['pair']
            for seed in (0,1):
                keys=[f'{i+j:02d}-{seed}' for j in (0,1)]
                present=[boxes[m+'/'+k][ps[i]['pair'][0]][0]>=.5 for k in keys]
                a,b=[scores[m,k] for k in keys]
                assignment=1 if a+b>1e-6 else 0 if a+b< -1e-6 else .5
                both=int(a>0 and b>0)
                rows.append([assignment,both,int(all(present)),both*int(all(present)),(a+b)/2])
        metrics[m]=dict(zip(['assignment','both','visible','grounded','margin'],np.array(rows).T))
        out[m]={k:round(float(v.sum() if k!='margin' else v.mean()),6) for k,v in metrics[m].items()}
        print(m,out[m])
    ids=np.repeat(np.arange(32),2)
    for a,b in [('backdrop','shuffled'),('stage','ground'),('stage','reference'),('fixed','backdrop')]:
        out[a+'_minus_'+b]={k:interval(v-metrics[b][k],ids) for k,v in metrics[a].items()}
    save('settings',out)
if __name__=='__main__':dict(render=render,report=report)[sys.argv[1]]()
