"""Compare each model and its controls on paired, uncropped photos."""
import numpy as np
from dataset import *
from scipy.stats import binomtest
def paired(a,b):
    w=int((a&~b).sum());l=int((b&~a).sum())
    d=a.astype(float)-b
    half=1.96*d.std(ddof=1)/len(d)**.5
    return dict(wins=w,losses=l,delta=d.mean(),ci=[d.mean()-half,d.mean()+half],p=binomtest(w,w+l).pvalue if w+l else 1.)
def merged():
    pred=load('predictions');v=load('votes')
    if Path('views.json').exists():
        for i,a in load('views').items():pred[i].update(a)
    assert set(v)==set(pred)
    for i in pred:pred[i].update(v[i])
    return pred
def main():
    g=load('groups');masks=load('targets');pred=merged()
    orig=load('fullframe')
    same=sum(np.allclose(pred[str(r['id'])]['former'][:2],r['L1'][:2]) for r in orig)
    print('replay',same,len(orig))
    out={};verdict={}
    for part in ['cal','cars','bikes','reserve']:
        ids=g[part];n=len(ids)
        keys=list(pred[str(ids[0])])
        xy=np.array([[pred[str(i)][k][:2] for i in ids] for k in keys])
        assert xy.min()>=0 and xy.max()<1
        a=np.stack([check(target(i,masks),xy.reshape(-1,2)).reshape(len(keys),n) for i in ids],axis=1)
        good={k:h.diagonal() for k,h in zip(keys,a)}
        for j,i in enumerate(ids):
            verdict[str(i)]={k:bool(z[j]) for k,z in good.items()}
        group={}
        for k,m in zip(keys,a):
            group[k]=dict(n=n,hits=int(m.trace()),rate=m.trace()/n,permuted=m.mean(),vs_former=paired(good[k],good['former']))
            if k.endswith('_ordered'):
                for suffix in ('pooled','center'):
                    group[k]['vs_'+suffix]=paired(good[k],good[k.split('_')[0]+'_'+suffix])
        out[part]=group
        print(part,[(k,v['hits'],round(100*v['rate'],2),round(100*v['permuted'],2)) for k,v in group.items()])
        for k,s in group.items():
            if k.endswith('_ordered'):print(k,[(ref,s['vs_'+ref]['wins'],s['vs_'+ref]['losses'],round(s['vs_'+ref]['p'],4)) for ref in ['center','pooled','former']])
    save('metrics',out);save('verdict',verdict)
    save('replay',dict(total=len(orig),same=int(same)))
if __name__=='__main__':main()
