"""Caption gaps resampling contrast pairs as clusters. Also audit repeated source selections."""
from collections import defaultdict
import json
from pathlib import Path
import tarfile
import numpy as np


def main():
    with tarfile.open('results.tgz') as f:
        values=json.load(f.extractfile('scores.json'))
        traces=[json.loads(line) for line in f.extractfile('traces.jsonl')]
    prompts=json.loads(Path('prompts.json').read_text())
    scores={(r['method'],r['key']):r for r in values}
    gaps={}
    for baseline in ['legacy','rules','reference']:
        groups=defaultdict(list)
        for p in prompts:
            for seed in [0,1]:
                i=p['index']
                key=f'{i:02d}-{seed}'
                def success(mode):
                    return int(scores.get((mode,key),{}).get('rank')==1)
                groups[p.get('pair',i)].append(success('plan')-success(baseline))
        nums=np.array([sum(g) for g in groups.values()])
        denoms=np.array([len(g) for g in groups.values()])
        rng=np.random.default_rng(235)
        idx=rng.integers(len(groups),size=(10000,len(groups)))
        intervals=np.percentile(nums[idx].sum(1)/denoms[idx].sum(1),[2.5,97.5])
        gaps[baseline]=dict(difference=float(nums.sum()/denoms.sum()),interval=intervals.tolist())
    by={}
    for r in traces:
        if r['method']=='plan' and 'program' in r:
            by[r['key']]=tuple(tuple(o['ids']) for o in r['program']['objects'])
    initial=[k for k in by if k.endswith('-0')]
    repeats=sum(by[k]==by[k[:3]+'1'] for k in initial)
    all_ids={i for v in by.values() for a in v for i in a}
    out=dict(coverage=len(initial),same_fragment_sequences=repeats,unique_sources=len(all_ids),gaps=gaps)
    Path('extra.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':
    main()
