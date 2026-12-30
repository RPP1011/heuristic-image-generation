import json, numpy as np
from pathlib import Path
m=json.loads(Path("run/metrics.json" if Path("run/metrics.json").exists() else "metrics.json").read_text())
print(np.sum([x["counts"] for x in m],axis=0))
for a in ['base','smooth','ridge','full','real']:
    print(a, {k:np.mean([d[a][k] for x in m for d in x['draws']]).item() for k in ['distance','spread','gradient']})
    print(np.mean([d[a]['parts'] for x in m for d in x['draws']],0))
print([(x["name"],x["median_neighbor"],x["real_neighbor"],x["exact_matches"]) for x in m])
