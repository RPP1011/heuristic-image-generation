"""Reproduce paired estimates from archived image-level scores without a GPU."""
import json
from pathlib import Path
import numpy as np

def read(f):return json.loads(Path(f+'.json').read_text())
def interval(values,groups,stratify=False,cut=48):
    # Draw prompt clusters with replacement. Keep both seeds and all their categories together.
    rng=np.random.default_rng(202651)
    s=np.bincount(groups,weights=values,minlength=96)
    n=np.bincount(groups,minlength=96)
    g=np.flatnonzero(n)
    pools=[g[g<cut],g[g>=cut]] if stratify else [g]
    ix=np.concatenate([rng.choice(p,(10000,len(p))) for p in pools if len(p)],axis=1)
    b=s[ix].sum(1)/n[ix].sum(1)
    return np.round([np.mean(values),*np.percentile(b,[2.5,97.5])],6).tolist()
