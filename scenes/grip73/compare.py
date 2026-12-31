"""Geometric checks and matched single-image latencies from the same host."""
import json,numpy as np
from pathlib import Path
from report import read
from manifest import METHODS
from pair import audit
def compare():
    audit()
    geo=read('pairs')
    ref=list(map(json.loads,Path('reference.jsonl').read_text().splitlines()))[::8]
    times={};placement={}
    for m in METHODS:
        if m=='reference':
            ms=[x['seconds']*1000 for x in ref]
            rss=max(x['rss_kb'] for x in ref)*1024
            gpu=max(x['peak_gpu'] for x in ref)
        else:
            row=read('latency_'+m)
            ms=[row['ms'][f"{x['index']:02d}-0"] for x in ref]
            rss=row['rss'];gpu=0
        assert len(ms)==24
        times[m]=dict(n=len(ms),median_p95=np.percentile(ms,[50,95]).round(3).tolist(),
            rss=rss,gpu_allocated=gpu,usd_1000=round(np.mean(ms)*.27/3600,5))
        rows=list(geo[m].values())
        placement[m]=dict(detected=sum('detected' in x for x in rows),
            close=sum(x.get('detected',{}).get('close',False) for x in rows),
            planned=sum('planned' in x for x in rows),planned_close=sum(x.get('planned',{}).get('close',False) for x in rows))
    return dict(rate_usd_hour=.27,host='RTX A5000 24 GiB, Xeon Gold 6342, 7.65 CPU quota, 50 GB host RAM quota',
        timing=times,geometry=placement)
if __name__=='__main__':
    Path('compare.json').write_text(json.dumps(compare(),indent=2)+'\n')
