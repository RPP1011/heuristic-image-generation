from pathlib import Path
import shutil
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    p=b.new_page(offline=True)
    errors=[]
    p.on("pageerror",lambda e:errors.append(str(e)))
    p.goto(Path('pose_studio.html').resolve().as_uri())
    p.wait_for_function('window.document.querySelector("#stats").textContent.includes("cycle")',timeout=4000)
    p.check('#boxes')
    p.select_option('#verb','run')
    p.wait_for_function('document.querySelector("#stats").textContent.includes("run")')
    for m in ['plan','blind','distinct','action','contact']:
        p.select_option('#mode',m)
        p.wait_for_function('document.querySelector("#go") && !document.querySelector("#png").disabled')
        assert not p.inner_text('#error')
    p.click('#studyTab')
    assert p.locator('#gallery figure').count()==6
    p.click('#prev')
    assert '56 / 56' in p.inner_text('#caseInfo')
    p.click('#b')
    p.click('#edit')
    p.wait_for_function('!document.querySelector("#png").disabled')
    assert not p.inner_text('#error')
    p.set_viewport_size({'width':390,'height':840})
    assert p.evaluate('document.body.scrollWidth<=390')
    assert not errors,errors
    print('Offline page passed',p.inner_text('#stats'))
    b.close()
