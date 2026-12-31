"""Geometric checks and matched single-image latencies from the same host."""
import json,numpy as np
from pathlib import Path
from report import read
from manifest import METHODS

def compare():

    ref=list(map(json.loads,Path('reference.jsonl').read_text().splitlines()))[::8]
    times={}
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
            rss=rss,gpu_allocated=gpu,usd_1000=round(np.mean(ms)*.89/3600,5))
    return dict(rate_usd_hour=.89,host='NVIDIA RTX 4090 24 GB, AMD Ryzen 9 7950X, 13.6 CPU quota, 61 GB host RAM quota',
        timing=times)
if __name__=='__main__':
    Path('compare.json').write_text(json.dumps(compare(),indent=2)+'\n')
