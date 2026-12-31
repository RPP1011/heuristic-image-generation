"""Interleave generation methods serially to reduce timing bias from changing host load."""
from trial import Control
from relief import *
from etch import Etcher
from time import perf_counter
from plan import read,sha,save
from pathlib import Path
from tempfile import TemporaryDirectory
import random
def main():
    engines=dict(raster=Control(),clay=Engine('clay'),print=Engine('print'),relief=Engine(),etch=Etcher())
    prompts=read('holdout')
    logs={m:read('fresh_'+m) for m in engines}
    order=list(range(0,96,4))
    rng=random.Random(270513)
    rng.shuffle(order)
    measurements=[]
    with TemporaryDirectory() as d:
        for i in [1]+order:
            methods=list(engines)
            rng.shuffle(methods)
            row=dict(index=i,order=methods,ms={})
            q=prompts[i]
            for m in methods:
                e=engines[m]
                start=perf_counter()
                p=e.plan(q['text'],q['seeds'][0])
                raw=encode(e.render(p))
                Path(d,m+'.png').write_bytes(raw)
                elapsed=(perf_counter()-start)*1000
                assert sha(raw)==logs[m][f'{i:02d}-0']['sha']
                row['ms'][m]=round(elapsed,3)
            if i!=1:measurements.append(row)
    for m in engines:print(m,np.percentile([r['ms'][m] for r in measurements],[50,95]).round(2))
    save('latency',measurements)
    print('TIMED')
if __name__=='__main__':main()