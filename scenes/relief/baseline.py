"""Offline browser checks. Compare re-rendered PNG bytes to benchmark digests."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil,base64,hashlib,tarfile,json
from build import packed
with packed('archive') as ar:
    hashes={f:v for v,f in (r.decode().split() for r in ar.extractfile('hashes.txt'))}
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    p=b.new_page(offline=True)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    count=0
    p.goto(Path('../surroundings/surface_studio.html').resolve().as_uri())
    p.wait_for_function("record && !document.getElementById('png').disabled")
    from sample import generate
    for record in json.loads(Path('prompts.json').read_text()):
        for j,seed in enumerate(record['seeds']):
            png,_,_=generate(p,record['text'],seed,'directed')
            key=f"directed/{record['index']:02d}-{j}.png"
            assert hashlib.sha256(png).hexdigest()==hashes[key],key
            count+=1
    assert count==192 and not errors
    print(count,'matches to the unmodified surface studio')
    b.close()
