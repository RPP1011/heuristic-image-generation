"""Read externally estimated landmark and mask distances. Keep non-detections in denominator."""
from report import interval
from plan import read,save
from manifest import METHODS
import numpy as np

def report():
    src=read('observed');ps=read('natural');ks=sorted(read('natural_hashes')['reference'])
    raw=read('contacts');ids=np.array([int(k[:2]) for k in ks]);labels=[ps[i]['evidence']['role'] for i in ids]
    values={};out={}
    for m in METHODS:
        a=[src[m+'/'+k] for k in ks]
        v=values[m]={}
        for name in ['person','prop']:v[name]=np.array([int(r[name]>=.5) for r in a])
        v['both']=np.array([int('scale' in r) for r in a])
        v['near']=np.array([int(r.get(t,10)<=.29) for t,r in zip(labels,a)])
        v['strict']=np.array([int(r.get(t,10)<=.1) for t,r in zip(labels,a)])
        v['other']=np.array([int(r.get('foot' if t=='hand' else 'hand',10)<=.29) for t,r in zip(labels,a)])
        details={}
        if m!='reference':
            contact=np.array([raw[m+'/'+k].get(t,1e5)<=2 for t,k in zip(labels,ks)])
            details=dict(denominator=int(contact.sum()),near_given_touch=int(v['near'][contact].sum()),both_given_touch=int(v['both'][contact].sum()))
        out[m]=dict(**{f:int(w.sum()) for f,w in v.items()},hand=int(v['near'][:48].sum()),lower=int(v['near'][48:].sum()),**details)
    paired={}
    for m,b in [('transfer','wrist'),('transfer','opposite'),('transfer','joint'),('grip','transfer'),('grip','joint'),('framed','grip'),('framed','joint'),('grip','reference')]:
        paired[m+'_minus_'+b]={f:interval(v-values[b][f],ids,True,24) for f,v in values[m].items()}
    save('external',dict(images=out,deltas=paired))
    print(out)
if __name__=='__main__':report()
