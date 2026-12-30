"""Exploratory first-source direction arm. Reuse the main prompts, seeds and exact reference PNGs."""
from pathlib import Path
import json,hashlib,shutil
from playwright.sync_api import sync_playwright
from batch import setup,sample
def main():
    folder=Path('primary')
    out=folder/'out/primary'
    out.mkdir(parents=True,exist_ok=True)
    ref=folder/'out/reference'
    if not ref.exists():ref.symlink_to(Path('out/reference').resolve(),target_is_directory=True)
    shutil.copy('prompts.json',folder/'prompts.json')
    if Path('aesthetic.pth').exists():shutil.copy('aesthetic.pth',folder/'aesthetic.pth')
    rows=json.loads(Path('prompts.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        with (folder/'traces.jsonl').open('w') as log:
            for p in rows:
                for j,seed in enumerate(p['seeds']):
                    key=f"{p['index']:02d}-{j}"
                    f=out/(key+'.png')
                    row=sample(page,p['text'],seed,'primary',f)
                    print(json.dumps(dict(method='primary',key=key,seed=seed,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**row)),file=log)
                if p['index']%16==0:print(key,flush=True)
        b.close()
if __name__=='__main__':main()
