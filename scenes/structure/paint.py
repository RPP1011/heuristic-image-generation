"""Render both color assignments from the same prompts. No reference inputs."""
from batch import setup,sample
import json,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright

def main():
    root=Path('colors')
    prompts=json.loads((root/'prompts.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        with (root/'traces.jsonl').open('w') as f:
            for m in ('predicted','annotated'):
                folder=root/'out'/m;folder.mkdir(parents=True,exist_ok=True)
                for p in prompts:
                    for j,seed in enumerate(p['seeds']):
                        key=f"{p['index']:02d}-{j}"
                        r=sample(page,p['text'],seed,m,folder/(key+'.png'))
                        f.write(json.dumps(dict(method=m,key=key,seed=seed,**r))+'\n')
        b.close()
if __name__=='__main__':main()
