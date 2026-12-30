"""Check both studio interfaces and pixel identity with the benchmark."""
from pathlib import Path
import shutil
import json
from playwright.sync_api import sync_playwright
from PIL import Image,ImageChops


def ready(page):
    page.wait_for_function("!document.getElementById('png').disabled")


def main():
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path('surface_studio.html').resolve().as_uri())
        ready(page)
        page.screenshot(path='surface.jpg',quality=85)
        for width in (1280,390):
            page.set_viewport_size({'width':width,'height':910})
            page.evaluate('choose("A photo of a bench",40931)')
            ready(page)
            for mode in ('coarse','predict','coded','scramble','vector'):
                page.select_option('#mode',mode)
                ready(page)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                with page.expect_download() as f:
                    page.click('#png')
                pic=Image.open(f.value.path()).convert('RGB')
                assert pic.size==(1024,1024)
                if mode!='vector':
                    ref=Image.open(f'runs/{mode}/00000/samples/00000.png').convert('RGB')
                    assert ImageChops.difference(pic,ref).getbbox() is None
            page.select_option('#mode','predict')
            page.evaluate("""() => {
               choose('Three elephants',1212);
               el('slot').value='2';el('slot').dispatchEvent(new Event('change'));
               for(let f of [-.17,-.1,.05,.21])change('joint',f);
               change('flip',true);
               el('trace').click();el('trace').click();
            }""")
            ready(page)
            with page.expect_download() as f:
                page.click('#program')
            metadata=json.loads(f.value.path().read_text())
            assert metadata['mode']=='predict' and metadata['objects'][2]['joint']==.21
            assert not metadata['trace']
            page.evaluate("choose('A dog chasing a ball on the lawn',456)")
            page.click('#error button')
            ready(page)
            assert not page.inner_text('#error')
        assert not errors,errors
        browser.close()
        print('PASS: all modes, 2 widths, trace, rapid edits, reduced prompt, JSON and matched benchmark pixels')


if __name__=='__main__':
    main()
