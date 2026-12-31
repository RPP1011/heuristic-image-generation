"""Package exact CPU previews and exercise the offline edit round trip."""
import json,shutil,zipfile,subprocess,sys
from pathlib import Path
from plan import read
from playwright.sync_api import sync_playwright
rows=[read(f'grid/confirm-{i:02d}') for i in range(0,72,9)]
data=dict(cases=rows,terms=read('pigments')['terms'])
html=Path('studio.html').read_text().replace('PAYLOAD',json.dumps(data,separators=(',',':')).replace('<',r'\u003c'))
f=Path('surface-studio.html');f.write_text(html)
with zipfile.ZipFile('studio.zip','w') as z:z.writestr(zipfile.ZipInfo('studio.html'),html,compress_type=zipfile.ZIP_DEFLATED)
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    page=b.new_page(offline=True,viewport={'width':390,'height':820},accept_downloads=True)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(f.resolve().as_uri())
    page.click('#prev');assert page.input_value('#pick')=='7'
    page.click('#next');page.click('#swap');page.click('#reset')
    assert page.inner_text('#hash')==rows[0]['sha']
    page.locator('#first button').last.click()
    page.locator('#second button').nth(4).click()
    page.wait_for_function('document.images[0].naturalWidth===216')
    assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
    with page.expect_download() as dl:page.click('#save')
    dl.value.save_as('browser-edit.json')
    digest=page.inner_text('#hash');b.close()
subprocess.run([sys.executable,'draw.py','--replay','examples/confirm-00.json','--edit','browser-edit.json','--out','edited.png'],check=True)
assert read('edited')['sha']==read('test-edit')['expected']==digest
print('STUDIO',Path('studio.zip').stat().st_size)
