"""Offline paired renders. Rendering cannot read input images outside the training bank."""
import json
import time
from pathlib import Path
import resource
from common import cv, prompts, write
from plan import Planner
from paint import render
from generate import Generator


def run():
    then = time.perf_counter()
    model = Planner()
    baseline = Generator()
    print('load',time.perf_counter()-then, flush=True)
    cached = json.loads(Path('plans.json').read_text())
    for name in ('studio','matched','context'):
        (Path('out')/name).mkdir(parents=True,exist_ok=True)
    rows = []
    for p in prompts():
        for j,seed in enumerate(p['seeds']):
            key = f"{p['index']:02d}-{j}"
            if 'error' in cached[key]:
                rows.append(dict(key=key, reason=cached[key]['error']))
                continue
            start = time.perf_counter()
            plan = model.plan(p['text'],seed)
            assert plan == cached[key]
            t = time.perf_counter()
            frame,trace = render(model.records,plan)
            after = time.perf_counter()
            flat,_ = render(model.records,plan,studio=True)
            # Same partial caption interpretation in all methods. Compare
            # with the stronger of the two previously tested studio renderers.
            st = time.perf_counter()
            prior,_ = baseline.compose(plan['scene'],seed,control=True)
            duration = time.perf_counter()-st
            for name,im in [('studio', prior),('matched',flat),('context',frame)]:
                assert im.shape == (1024,1024,3)
                assert cv.imwrite(f'out/{name}/{key}.png', im,[cv.IMWRITE_PNG_COMPRESSION,1])
            rows.append(dict(key=key, seed=seed, plan_s=t-start, seconds=after-start,
                             studio_s=duration, trace=trace,
                             rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(p['index'], flush=True)
    write('run.json',rows)


if __name__ == '__main__':
    run()
