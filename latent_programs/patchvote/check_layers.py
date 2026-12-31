"""Verify local controls, images, and intervals on both wide and narrow displays."""

from playwright.sync_api import sync_playwright

from .data import CACHE, ROOT


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1250, "height": 1230}, offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_content((ROOT / "layers.html").read_text())
        page.wait_for_function("document.querySelector('#cards').dataset.ready==='1'")
        page.screenshot(path=CACHE / "diagnostic.png", full_page=True)
        for i in range(6):
            page.select_option("#trial", str(i))
            for j in range(3):
                page.select_option("#fit", str(j))
                page.wait_for_function(
                    "+document.querySelector('#cards').dataset.ready===revision"
                )
                assert page.locator("canvas").count() == 4
                assert page.evaluate(
                    "Array.from(document.querySelectorAll('canvas')).every(x=>x.toDataURL().length>5000)"
                )
        page.select_option("#trial", "4")
        page.select_option("#role", "1")
        page.check("#windows")
        page.wait_for_function(
            "+document.querySelector('#cards').dataset.ready===revision"
        )
        assert "laptop" in page.inner_text("#loc")
        for k in ("base", "lessons", "pairs", "all"):
            page.select_option("#metric", k)
            assert page.locator("#outcomes tbody tr").count() == (
                3 if k == "pairs" else 6
            )
        page.set_viewport_size({"width": 378, "height": 820})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=CACHE / "diagnostic-small.png")
        page.click("#next")
        assert "frisbee" in page.inner_text("#loc")
        assert not errors, errors
        browser.close()
        print("18 views, all metrics, both roles and two viewport widths OK.")


if __name__ == "__main__":
    run()
