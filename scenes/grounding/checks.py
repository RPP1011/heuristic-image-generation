"""Verify timing replays, paired validation F1, and object visibility on natural images."""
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
    for name,file in [('selective','export_ms.json'),('reference','reference_ms.json')]:
        logs=json.loads(Path(file).read_text())
        assert len(logs)==128 and set(logs)=={k for k in h if k.startswith(name+'/')}
        times[name]=dict(zip(('median','p95'),np.percentile(list(logs.values()),[50,95]).tolist()))
    with gzip.open('objects.json.gz','rt') as f:rows=json.load(f)
    truth={r['image']:set(r['labels']) for r in rows}
    prompts=json.loads(Path('prompts.json').read_text())
    metrics={}
    for m in METHODS:
        actual=reported=correct=0
        visible=proposed=0
        for p in prompts[32:]:
            y=truth[p['image']]
            for j in range(2):
                key=f"{p['index']:02d}-{j}"
                pred={c for c,v in detections[m+'/'+key].items() if v[0]>=.5}
                actual+=len(y);reported+=len(pred);correct+=len(pred&y)
                if m!='reference':
                    plan={o['name'] for o in traces[m,key]['objects']}
                    proposed+=len(plan);visible+=len(pred&plan)
        metrics[m]=dict(actual=actual,reported=reported,correct=correct,
                       agreement_f1=2*correct/(actual+reported),proposed=proposed,visible=visible)
    # Paired resampling at image level. All modes use identical image IDs.
    names=['original','linear','combined','selective']
    counts=np.array([[[2*len(set(r[m])&set(r['labels'])),len(r[m])+len(r['labels'])]
                      for m in names] for r in rows])
    rng=np.random.default_rng(839)
    draws=[]
    for i in range(50):
        sample=counts[rng.integers(len(rows),size=(100,len(rows)))].sum(1)
        f1=sample[:,:,0]/sample[:,:,1]
        draws.append(f1-f1[:,0:1])
    delta=dict(zip(names,np.percentile(np.vstack(draws),[2.5,97.5],axis=0).T.tolist()))
    out=dict(replay_ms=times,validation_delta_F1_95=delta,natural_visibility=metrics)
    Path('checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
