"""Verify timed PNG replays and cluster mask accuracy differences by image."""
import gzip,json
from pathlib import Path
import numpy as np
from build import packed
from analyze import METHODS

def main():
    with packed('archive') as f:
        h={file:v for v,file in (line.decode().split() for line in f.extractfile('hashes.txt'))}
        detections=json.load(f.extractfile('detections.json'))
        traces={(r['method'],r['key']):r['program'] for r in map(json.loads,f.extractfile('traces.jsonl'))}
    times={}
    for name,file in [('transfer','export_ms.json'),('reference','reference_ms.json')]:
        logs=json.loads(Path(file).read_text())
        assert len(logs)==128 and set(logs)=={k for k in h if k.startswith(name+'/')}
        times[name]=dict(zip(('median','p95'),np.percentile(list(logs.values()),[50,95]).tolist()))
    with gzip.open('mask_predictions.json.gz','rt') as f:rows=json.load(f)
    image,idx=np.unique([r['image'] for r in rows],return_inverse=True)
    methods=('legacy','typical','contrast')
    n=np.bincount(idx)
    hits=np.stack([np.bincount(idx,weights=[int(r[m]==r['name']) for r in rows]) for m in methods],axis=1)
    expected=json.loads(Path('mask_report.json').read_text())
    assert all(hits[:,j].sum()==expected[m]['hit'] for j,m in enumerate(methods))
    rng=np.random.default_rng(132)
    sample=[]
    for _ in range(50):
        k=rng.integers(len(n),size=(100,len(n)))
        sample.append(hits[k].sum(1)/n[k].sum(1)[:,None])
    v=np.vstack(sample)
    delta={methods[i]+'-'+methods[j]:np.percentile(v[:,i]-v[:,j],[2.5,97.5]).tolist() for i,j in [(1,0),(2,1),(2,0)]}
    out=dict(replay_ms=times,mask_image_count=len(n),mask_accuracy_difference_95=delta)
    Path('checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
