"""Render all conditions offline with the same page used by the CLI."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,shutil,psutil,hashlib
from sample import generate

MODES=['prior','chords','direct','transfer','support']
def memory():
    p=psutil.Process()
    total=0
    for q in [p]+p.children(recursive=True):
        try:total+=q.memory_info().rss
        except psutil.NoSuchProcess:pass
    return total
def worker(mode):
    prompts=json.loads(Path('prompts.json').read_text())
    dest=Path('.')
    dest.mkdir(exist_ok=True)
    with sync_playwright() as pw,open(dest/(mode+'.jsonl'),'w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        path={'support':'stroke_extended.html','prior':'../relief/relief_studio.html'}.get(mode,'stroke_studio.html')
        page.goto(Path(path).resolve().as_uri())
        credits={}
        page.wait_for_function("record && !document.getElementById('png').disabled")
        out=dest/'out'/mode
        out.mkdir(parents=True,exist_ok=True)
        for p in prompts:
            for j,seed in enumerate(p['seeds']):
                k=f"{p['index']:02d}-{j}"
                pic,record,ms=generate(page,p['text'],seed,'joint' if mode=='prior' else mode)
                q=record['plan']
                if mode=='prior':credits[k]=record['sources']
                (out/(k+'.png')).write_bytes(pic)
                print(json.dumps(dict(method=mode,key=k,seed=seed,rss=memory(),ms=ms,program=q)),file=log)
            if p['index']%16==0:print(mode,k,flush=True)
        if credits:Path('prior_credits.json').write_text(json.dumps(credits))
        b.close()
def main():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,MODES))
    Path('traces.jsonl').write_bytes(b''.join(Path(m+'.jsonl').read_bytes() for m in MODES))

if __name__=='__main__':
    main()
