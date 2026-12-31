"""Make a reproducible contact sheet and offline word-ablation example."""
from pathlib import Path
import shutil,zipfile
from playwright.sync_api import sync_playwright
from omit import inspect,read
r=read('holdout')[0]
assert inspect(r['text'],r['seeds'][0],'wash',True)==read('effects')['00-0']
with zipfile.ZipFile('words.zip','w',zipfile.ZIP_DEFLATED) as z:z.write('words.html')
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    page=b.new_page(offline=True,viewport={'width':1320,'height':880})
    page.goto(Path('words.html').resolve().as_uri())
    page.wait_for_function("document.images.length===8 && Array.from(document.images).every(im=>im.naturalWidth===310)")
    page.screenshot(path='words.jpg',quality=87,full_page=True)
    b.close()
print('WORDS')
