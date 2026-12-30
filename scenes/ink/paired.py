"""Check pairing across the two additional evaluations and bootstrap by prompt."""
from pathlib import Path
import json, numpy as np

def main():
    data=json.loads(Path('broad.json').read_text())
    by={(r['method'],r['key']):r for r in data}
    methods=['snap','scene','reference']
    assert len(data)==len(by)==288
    keys=[f'{i:02d}-{j}' for i in range(48) for j in (0,1)]
    for key in keys:
        assert len({(by[m,key]['seed'],by[m,key]['row']) for m in methods})==1
    labels=np.array([by['scene',k]['category'] for k in keys[::2]])
    assert len(np.unique(labels))==12
    samples={}
    for m in methods:
        rows=[by[m,k] for k in keys]
        a=np.array([[r['rank']==1,r['align'],r['aesthetic'],r['distance']] for r in rows])
        samples[m]=a.reshape(48,2,4).mean(1)
    for other in ['snap','reference']:
        d=samples['scene']-samples[other]
        rng=np.random.default_rng(5432)
        means=np.zeros((10000,4))
        for label in np.unique(labels):
            ii=np.flatnonzero(labels==label)
            assert len(ii)==4
            means+=d[rng.choice(ii,(10000,4))].mean(1)/12
        print('Parti subset, scene minus',other)
        for name,est,values in zip(['retrieval','alignment','aesthetic','distance'],d.mean(0),means.T):
            print(name,round(float(est),5),np.round(np.percentile(values,[2.5,97.5]),5))
    # Matched isolated test. Check how often a class benefits when the
    # prototype contains several compartments at fitting resolution.
    rows=json.loads(Path('isolated.json').read_text())
    rim=json.loads(Path('border.json').read_text())
    for low,high in [(0,0),(1,1),(2,1000)]:
        z=[(a,b) for a,b in zip(rows,rim) if low<=a['faces']<=high]
        print('faces',low,'to',high,'n',len(z),'flat/rim/detail',
              sum(a['flat']['rank']==1 for a,b in z),sum(b['rank']==1 for a,b in z),
              sum(a['detail']['rank']==1 for a,b in z))
if __name__=='__main__':main()
