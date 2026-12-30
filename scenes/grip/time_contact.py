"""Post hoc timed replay of the articulated contact variant."""
from pathlib import Path
import shutil, json, hashlib
from build import packed
from sample import generate
from playwright.sync_api import sync_playwright

def main():
    with packed('archive') as archive:
        hashes={k:h for h,k in (line.decode().split() for line in archive.extractfile('hashes.txt'))}
    timings={}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True)
        page.goto(Path('grip_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        for p in json.loads(Path('prompts.json').read_text()):
            for j,seed in enumerate(p['seeds']):
                png,_,ms=generate(page,p['text'],seed,'snap')
                key=f"snap/{p['index']:02d}-{j}.png"
                assert hashlib.sha256(png).hexdigest()==hashes[key]
                timings[key]=ms
        browser.close()
    assert len(timings)==192
    Path('contact_ms.json').write_text(json.dumps(timings,indent=2)+'\n')
    print('192 contact images matched')
if __name__=='__main__':main()
