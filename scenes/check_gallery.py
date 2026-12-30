"""Optional Playwright smoke test for the standalone gallery."""
from pathlib import Path
import shutil
from playwright.sync_api import sync_playwright

with sync_playwright() as runner:
    browser = runner.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    page = browser.new_page()
    page.goto(Path('scene_comparison.html').resolve().as_uri())
    assert page.locator('article').count() == 12
    assert page.locator('.tile.s').count() == 12
    for width in (390, 1280):
        page.set_viewport_size(dict(width=width, height=900))
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        for key in ('primary','aggregate','fused'):
            page.locator(f'label[for={key}]').click()
            assert page.locator('#'+key).is_checked()
            assert page.evaluate("""async () => {
             const urls=new Set([...document.querySelectorAll('.ours,.more,.s')].map(e=>getComputedStyle(e).backgroundImage))
             if (urls.size !== 3) return false;
             return (await Promise.all([...urls].map(async x=>{
              const img=new Image(); img.src=x.slice(5,-2); await img.decode(); return img.width===1056
             }))).every(Boolean)
            }""")
        page.locator('summary').first.click()
        assert page.locator('details[open]').count() == 1
        page.locator('summary').first.click()
    browser.close()
    print('Passed gallery checks')
