"""Render all conditions offline with the same page used by the CLI."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,shutil,psutil,hashlib
from sample import generate

MODES=['contact','solid','pooled','fitted','distinct']
def memory():
    p=psutil.Process()
    total=0
    for q in [p]+p.children(recursive=True):
        try:total+=q.memory_info().rss
        except psutil.NoSuchProcess:pass
    return total
def main(material=False):
    prompts=json.loads(Path('prompts.json').read_text())
    boxes={}
    dest=Path('materials' if material else '.')
    dest.mkdir(exist_ok=True)
    with sync_playwright() as pw,open(dest/'traces.jsonl','w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('furniture_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        for mode in (['flat','block','transfer'] if material else MODES):
            out=dest/'out'/mode
            out.mkdir(parents=True,exist_ok=True)
            for p in prompts:
                for j,seed in enumerate(p['seeds']):
                    k=f"{p['index']:02d}-{j}"
                    pic,record,ms=generate(page,p['text'],seed,mode)
                    q=record['plan']
                    signature=[(o['name'],o['box'],o['depth']) for o in q['objects']]
                    assert boxes.setdefault(k,signature)==signature,(k,mode)
                    (out/(k+'.png')).write_bytes(pic)
                    print(json.dumps(dict(method=mode,key=k,seed=seed,rss=memory(),ms=ms,program=q)),file=log)
                if p['index']%16==0:print(mode,k,flush=True)
        b.close()
if __name__=='__main__':
    import sys
    main('--materials' in sys.argv)
