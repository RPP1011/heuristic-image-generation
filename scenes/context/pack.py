"""Make small browser-viewable sheets, preserving seed order and failed prompts."""
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
from common import cv, write
from credits import credit


def main():
    plans = json.loads(Path('plans.json').read_text())
    records = json.loads(Path('training.json').read_text())
    trace = {}
    for key,p in plans.items():
        if 'error' not in p:
            for i in p['backgrounds']+[a['source'] for a in p['foreground']]:
                trace[i] = {k:records[i][k] for k in ('source','image','license')}
    # Add the original studio method's donors as well.
    from generate import Generator
    model = Generator()
    metadata = {}
    for key,p in plans.items():
        if 'error' in p:
            continue
        _,layers = model.compose(p['scene'],p['seed'],side=256,control=True)
        metadata[key] = ['s'+str(o['sources'][0]) for o in layers]
        for o in layers:
            i = o['sources'][0]
            trace['s'+str(i)] = {k:model.records[i][k] for k in ('source','image','license')}
    write('studio_ids.json',metadata)
    with ThreadPoolExecutor(4) as pool:
        write('sources.json',dict(pool.map(credit,trace.items())))
    print(len(trace),'source IDs')


if __name__ == '__main__':
    main()
