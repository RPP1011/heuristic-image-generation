"""Explore table replacement after the main study. Same prompts, frozen scene plans."""
from pathlib import Path
import json, hashlib, shutil
from playwright.sync_api import sync_playwright
from sample import generate
from build import packed

def run(page,folder):
    dest=Path('tables')/folder
    dest.mkdir(parents=True,exist_ok=True)
    rows=json.loads((Path(folder)/'prompts.json').read_text())
    (dest/'prompts.json').write_text(json.dumps(rows,indent=2)+'\n')
    with packed(Path(folder)/'archive') as f:
        traces={r['key']:r['program'] for r in map(json.loads,f.extractfile('traces.jsonl')) if r['method']=='contact'}
        old={k:h for h,k in (line.decode().split() for line in f.extractfile('hashes.txt'))}
    affected=set()
    with open(dest/'traces.jsonl','w') as log:
        for mode in ('solid','seat'):
            out=dest/'out'/mode
            out.mkdir(parents=True,exist_ok=True)
            for p in rows:
                for j,seed in enumerate(p['seeds']):
                    k=f"{p['index']:02d}-{j}"
                    pic,record,ms=generate(page,p['text'],seed,mode)
                    a=traces[k]
                    b=record['plan']
                    h=hashlib.sha256(pic).hexdigest()
                    if any(o['name']=='dining table' for o in a['objects']):
                        affected.add(k)
                    else:
                        assert h==old['contact/'+k+'.png'],(mode,k)
                    if mode=='solid':
                        assert [o['box'] for o in a['objects']]==[o['box'] for o in b['objects']]
                    assert [o['name'] for o in a['objects']]==[o['name'] for o in b['objects']]
                    (out/(k+'.png')).write_bytes(pic)
                    print(json.dumps(dict(method=mode,key=k,sha256=h,program=b)),file=log)
            print(folder,mode,len(affected),flush=True)
    for target,source in [(dest/'out/reference',Path(folder)/'out/reference'),(dest/'aesthetic.pth',Path('aesthetic.pth'))]:
        if not target.exists():target.symlink_to(source.absolute())

if __name__=='__main__':
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('support_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        run(page,'.')
        run(page,'observed')
        b.close()
