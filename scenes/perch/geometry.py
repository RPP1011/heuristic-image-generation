"""Separate intended ordering from visible recognition and mask contact."""
import numpy as np
from report import read
from relations import SUPPORT

def run():
    p=read('pairs')
    rows=read('paired_trace')
    hashes=read('paired_hashes')
    for m,traces in rows.items():
        order=0
        gaps=[]
        outside=0
        for key,r in traces.items():
            prompt=p[int(key[:2])]
            assert r['names']==[prompt['first'],prompt['second']]
            a,b=r['boxes']
            d=int(prompt['relation']!='left')
            order+=int(a[d]+a[d+2]<b[d]+b[d+2])
            if prompt['relation']=='on':gaps.append(b[1]-a[3])
            for box in [a,b]:
                outside+=int(any(box[i]+r['offset'][i%2]<0 or box[i]+r['offset'][i%2]>1024 for i in range(4)))
        print(m,order,'ordered /',len(traces),'clipped boxes',outside,
              'on subset median box gap',round(float(np.median(gaps)),2))
    assert all(v[0]==hashes['box'][k][0] for k,v in hashes['perch'].items() if int(k[:2])>=24)
    assert sum(v[0]!=hashes['box'][k][0] for k,v in hashes['perch'].items())==48
    for g in ['fresh','natural']:
        ps=read('holdout' if g=='fresh' else g)
        h=read(g+'_hashes')
        active=[i for i in range(len(ps)) if h['perch'][f'{i:02d}-0'][1]]
        print(g,active,'on reviewed subset',len(set(active)&set(SUPPORT)) if g=='natural' else None)
        assert all(h['perch'][k][0]==h['off'][k][0] for k in h['off'] if not h['perch'][k][1])
if __name__=='__main__':run()
