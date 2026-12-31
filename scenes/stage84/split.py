"""Exploratory interventions on the same Backdrop program after seeing the main results."""
import sys
from pathlib import Path
from plan import read,save,sha
import numpy as np
methods=['solo','anchor','wash']
def render(mode):
    from stage84 import Stage
    from stream import encode
    import atmosphere as atm
    assert mode in methods
    orig=atm.synthesize
    def change(p):
        out,layers,gap,_,stats=orig(p,True)
        p['backdrop']['stats']=stats
        if mode=='wash':return atm.blur(out,7.)
        if mode=='solo':return layers[0]
        alpha=atm.blur((gap[0]<.5).astype('f'),2.5)[:,:,None]
        return alpha*layers[0]+(1-alpha)*out
    e=Stage('backdrop');h=read('fresh_hashes')['backdrop']
    dest=Path('split','fresh',mode);dest.mkdir(parents=True,exist_ok=True)
    rows={}
    for i,q in enumerate(read('holdout')):
        for j,seed in enumerate(q['seeds']):
            k=f'{i:02d}-{j}'
            p=e.plan(q['text'],seed)
            if i%12==0:
                atm.synthesize=orig
                assert sha(encode(e.render(p)))==h[k][0]
                p=e.plan(q['text'],seed)
            atm.synthesize=change
            buf=encode(e.render(p))
            assert sha(buf)!=h[k][0]
            (dest/(k+'.png')).write_bytes(buf)
            rows[k]=[sha(buf),0]
    save('split/'+mode,rows)
    print(mode,len(rows),flush=True)
def report():
    from report import interval
    rows=read('fresh_scores')+read('split_scores')
    out={};metrics={}
    for m in ['ground','backdrop']+methods:
        rr=sorted((q for q in rows if q['method']==m),key=lambda q:q['key'])
        assert len(rr)==192 and len(set(q['key'] for q in rr))==192
        metrics[m]=dict(hit=np.array([int(q['rank']==1) for q in rr]),
            aesthetic=np.array([q['aesthetic'] for q in rr]),alignment=np.array([q['align'] for q in rr]),
            diversity=np.repeat([q['seed_distance'] for q in rr[::2]],2))
        out[m]={k:round(float(v.mean()),6) if k!='hit' else int(v.sum()) for k,v in metrics[m].items()}
        print(m,out[m])
        if m in methods:
            out[m+'_minus_backdrop']={k:interval(v-metrics['backdrop'][k],np.repeat(np.arange(96),2),True,cut=48)
                for k,v in metrics[m].items()}
    save('split',out)
if __name__=='__main__':
    op=sys.argv[1]
    if op=='report':report()
    elif op=='collect':
        save('split/fresh_hashes',{m:read('split/'+m) for m in methods})
    else:render(op)
