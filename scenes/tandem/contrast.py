"""Secondary analysis only. Compare clustered layouts to the same prompts under Tandem."""
from pathlib import Path
import numpy as np
import json
from report import read,interval

def compare(g):
    H={**read(g+'_hashes'),**read('extra/'+g+'_hashes')}
    K=sorted(H['tandem'])
    D=read('extra/'+g+'_trace')['prototype']
    assert all(D[k]['active']==bool(H['tandem'][k][1]) for k in K)
    assert all(H['prototype'][k]==H['tandem'][k] for k in K if not D[k]['active'])
    S={(s['method'],s['key']):s for s in read(g+'_scores')+read('extra/'+g+'_scores')}
    B={**read(g+'_boxes'),**read('extra/'+g+'_boxes')}
    if g=='focus':P={**read('proximity'),**read('extra/proximity')}
    shared=[((r['actor'][0],r['photo'])) for r in D.values() if r['active']]
    result=dict(n=len(K),clustered=sum(r['cluster'] is not None for r in D.values()),
        changed=sum(H['tandem'][k][0]!=H['prototype'][k][0] for k in K),
        unique_layouts=len({r['source'] for r in D.values() if r['active']}),
        unique_pairs=len(set(shared)))
    data={}
    for m in ['tandem','prototype']:
        scores=data[m]={}
        raw=[]
        for k in K:
            r=S[m,k]
            b=B[m+'/'+k]
            raw.append([r['rank']==1,r['align'],r['aesthetic'],S[m,k[:-1]+'0']['seed_distance'],b['person'][0]>=.5,
                min(v[0] for z,v in b.items() if z!='person')>=.5,min(v[0] for v in b.values())>=.5])
        for name,v in zip(['caption','align','aesthetic','diversity','person','prop','both'],np.array(raw).T):scores[name]=v
        if g=='focus':
            margins=np.array([S[m,k]['action_margin'] for k in K]).reshape(-1,2,2).sum(1)
            scores['assignment']=((margins>0)+.5*(margins==0)).flatten()
            gap=np.array([-1. if P[m+'/'+k]['distance'] is None else P[m+'/'+k]['distance'] for k in K]).reshape(-1,2,2)
            scores['mask_both']=((gap[:,0]>=0)&(gap[:,0]<=.03)&(gap[:,1]>.03)).astype(float).ravel()
        result[m]={n:float(x.mean()) for n,x in scores.items()}
    result['change']={}
    for field,v in data['prototype'].items():
        groups=np.arange(len(v))//2 if g=='natural' else np.repeat(np.arange(8),len(v)//8)
        result['change'][field]=interval(v-data['tandem'][field],groups)
    return result
if __name__=='__main__':
    out={g:compare(g) for g in ['focus','natural']}
    Path('contrast.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
