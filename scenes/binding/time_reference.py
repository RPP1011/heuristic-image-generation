"""Standalone reference only. No generator code is called in this process."""
import json,hashlib,io
from build import packed
from pathlib import Path
from time import perf_counter
import resource
import torch
from diffusers import SanaSprintPipeline

def run(step=1):
    records = json.loads(Path('prompts.json').read_text())
    with packed('archive') as archive:
        hashes={k:h for h,k in (line.decode().split() for line in archive.extractfile('hashes.txt'))}
    timings={}
    start = perf_counter()
    pipe = SanaSprintPipeline.from_pretrained('sprint-weight', torch_dtype=torch.bfloat16,
                                          local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    print('load', perf_counter()-start)
    for p in records:
        for j, seed in enumerate(p['seeds']):
            torch.cuda.synchronize()
            t = perf_counter()
            pic = pipe(prompt=p['text'], num_inference_steps=step, height=1024, width=1024,
                       intermediate_timesteps=None,
                       generator=torch.Generator('cuda').manual_seed(seed)).images[0]
            torch.cuda.synchronize()
            buffer=io.BytesIO()
            pic.save(buffer, format='PNG', compress_level=1)
            png=buffer.getvalue()
            ms=1000*(perf_counter()-t)
            key=f"reference/{p['index']:02d}-{j}.png"
            if hashlib.sha256(png).hexdigest()!=hashes[key]:
                raise ValueError('Mismatch for '+key)
            timings[key]=ms
        print(p['index'],round(ms,1),flush=True)
    assert len(timings)==192
    Path('reference_ms.json').write_text(json.dumps(timings,indent=2)+'\n')
    print('192 matched')
if __name__=='__main__':run()
