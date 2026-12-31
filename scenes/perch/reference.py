"""Standalone reference only. No generator code is called in this process."""
import json,sys
from pathlib import Path
from time import perf_counter
import resource,hashlib
import torch
from diffusers import SanaSprintPipeline

def run(step=1):
    pairs='--pairs' in sys.argv
    natural='--natural' in sys.argv
    records = json.loads(Path('natural.json' if natural else 'pairs.json' if pairs else 'holdout.json').read_text())
    out = Path('natural/reference' if natural else 'paired/reference' if pairs else 'fresh/reference')
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    pipe = SanaSprintPipeline.from_pretrained('sprint-weight', torch_dtype=torch.bfloat16,
                                              local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    print('load', perf_counter()-start)
    with open('natural.jsonl' if natural else 'paired.jsonl' if pairs else 'reference.jsonl', 'w') as log:
        for p in records:
            for j, seed in enumerate(p['seeds']):
                torch.cuda.synchronize()
                t = perf_counter()
                pic = pipe(prompt=p['text'], num_inference_steps=step, height=1024, width=1024,
                           intermediate_timesteps=None,
                           generator=torch.Generator('cuda').manual_seed(seed)).images[0]
                torch.cuda.synchronize()
                modeltime=perf_counter()-t
                assert pic.size == (1024,1024)
                pic.save(out/f"{p['index']:02d}-{j}.png", compress_level=1)
                elapsed=perf_counter()-t
                sha=hashlib.sha256((out/f"{p['index']:02d}-{j}.png").read_bytes()).hexdigest()
                row = dict(sha=sha,modeltime=modeltime,index=p['index'], seed=seed, seconds=elapsed, peak_gpu=torch.cuda.max_memory_allocated(),
                           rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                print(json.dumps(row), file=log, flush=True)
            print(p['index'], round(elapsed,3), round(row['peak_gpu']/1e9,3), flush=True)

if __name__ == '__main__':
    run()
