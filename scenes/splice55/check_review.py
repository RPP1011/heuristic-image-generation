"""Exercise both resolutions with a temporary interaction. No human ballots are synthesized or saved."""
import shutil
from pathlib import Path
from review import make
from playwright.sync_api import sync_playwright
def check():
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        for full in [True,False]:
            make(43292,full)
            page=browser.new_page(offline=True,viewport={'width':390,'height':840})
            page.goto(Path('review.html').resolve().as_uri())
            page.wait_for_function("Array.from(document.querySelectorAll('#pairs img')).filter(im=>im.naturalWidth==="+str(1024 if full else 208)+").length===4")
            assert page.evaluate('document.body.scrollWidth<=390')
            page.locator('section img').first.click()
            assert page.locator('dialog').is_visible()
            page.keyboard.press('Escape')
            assert page.locator('#advance').is_disabled()
            for field in page.locator('fieldset').all():field.locator('button').last.click()
            page.click('#advance')
            assert '2 / 96' in page.inner_text('#progress')
            page.click('#back')
            assert page.locator('fieldset button[aria-pressed=true]').count()==4
            with page.expect_download() as event:page.click('#save')
            assert event.value.suggested_filename=='votes-43292.json'
            event.value.delete()
            page.close()
        browser.close()
    print("SUCCESS")
if __name__=='__main__':check()
