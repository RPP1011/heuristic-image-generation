"""Matched interactions and independent visibility / contact checks."""
import numpy as np
from report import interval
from manifest import METHODS
from plan import read,save
def report():
    ps=read('focus');scores={(q['method'],q['key']):q['action_margin'] for q in read('focus_scores')}
    contacts=read('focus_contact')
    out={}
    for label,ids in [('all',range(32)),('beside',range(16)),('looking',range(16,32))]:
        metrics={};r=out[label]={}
        for m in METHODS:
            rows=[]
            for i in ids:
                assert ps[i*2]['seeds']==ps[i*2+1]['seeds']
                for j in [0,1]:
                    keys=[f'{k:02d}-{j}' for k in (2*i,2*i+1)]
                    a,b=[scores[m,k] for k in keys]
                    h=[contacts[m+'/'+k] for k in keys]
                    near=[q.get('gap',2)<.095 for q in h]
                    seen=['gap' in q for q in h]
                    matched=a>0 and b>0
                    rows.append([int(a+b>1e-6)+.5*int(abs(a+b)<=1e-6),matched,seen[0],seen[1],all(seen),
                        near[0],near[1],all(seen) and near[0] and not near[1],matched and all(seen),
                        (a+b)*.5])
            metrics[m]=dict(zip(['assignment','prefer','seen_a','seen_b','both','near_a','near_b','separated','strict','margin'],np.array(rows).T))
            r[m]={k:round(float(v.sum() if k!='margin' else v.mean()),6) for k,v in metrics[m].items()}
        for m,n in [('relay','folio'),('paired','pose'),('aligned','paired'),('relay','aligned'),('relay','reference')]:
            r[m+'_minus_'+n]={k:interval(v-metrics[n][k],np.repeat(np.arange(len(ids)),2)) for k,v in metrics[m].items()}
    natural=read('natural_contact')
    out['natural']={}
    for m in METHODS:
        def subset(old):
            a=[r for k,r in natural.items() if k.startswith(m+'/') and (int(k.split('/')[1].split('-')[0])<16)==old]
            return dict(n=len(a),both=sum('gap' in t for t in a),near=sum(t.get('gap',2)<.095 for t in a))
        out['natural'][m]=dict(previous=subset(True),fresh=subset(False))
    save('contacts',out);print(out['all']['relay'],flush=True)
if __name__=='__main__':report()
