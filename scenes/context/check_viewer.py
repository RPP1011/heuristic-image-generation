"""Optional Playwright test using an installed Chromium headless shell."""
from pathlib import Path
import shutil
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    page = browser.new_page()
    errors = []
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(Path('scene_study.html').resolve().as_uri())
    assert page.locator('option').count()==48
    for width in (390,1280):
        page.set_viewport_size({'width':width,'height':900})
        report = page.evaluate("""async () => {
            const urls=new Set();
            let failed=0, images=0;
            for(let k=0;k<48;k++) {
                el('jump').value=String(k);el('jump').onchange();
                for(const id of ['a','b']) {
                    el(id).click();
                    if(document.documentElement.scrollWidth>innerWidth) throw Error('width');
                    for(const pic of document.querySelectorAll('.pic')) {
                        const src=getComputedStyle(pic).backgroundImage;
                        if(src==='none') failed++; else {urls.add(src); images++}
                    }
                }
            }
            for(const src of urls) {const im=new Image(); im.src=src.slice(5,-2);await im.decode();
              if(im.height!==2880)throw Error('bad sheet')}
            return [failed,images,urls.size];
        }""")
        assert report==[30,546,16],report
        page.locator('#next').click()
        assert page.locator('#jump').input_value()=='0'
        page.locator('#prev').click()
        assert page.locator('#jump').input_value()=='47'
    assert not errors,errors
    browser.close()
    print('Viewer checked at both widths')
