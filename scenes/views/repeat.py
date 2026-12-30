"""Retest the frozen transfer renderer on the earlier scene-planning prompts."""
import hashlib,json,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
from batch import setup,sample

def main():
    root=Path('retest')
    out=root/'out/transfer'
    out.mkdir(exist_ok=True,parents=True)
    prompts=json.loads(Path('../grounding/prompts.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        with (root/'draws.jsonl').open('w') as log:
            for r in prompts:
                for j,seed in enumerate(r['seeds']):
                    key=f"{r['index']:02d}-{j}"
                    path=out/(key+'.png')
                    row=sample(page,r['text'],seed,'transfer',path)
                    print(json.dumps(dict(key=key,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    seed=seed,program=row['program'])),file=log)
                if r['index']%16==0:print('retest',key,flush=True)
        b.close()
if __name__=='__main__':main()
