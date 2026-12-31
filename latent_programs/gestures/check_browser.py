"""Check region moves, surface controls, undo and pixel agreement offline."""

from playwright.sync_api import sync_playwright

from affinity.check_browser import check_regions
from discovery.check_browser import check
from quality.check_browser import main

from .generate import plan
from .inspect import FOLDER
from .light import plan as lit


def verify():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1240, "height": 990})
        page.set_content((FOLDER / "scenes.html").read_text())
        page.wait_for_function(
            "document.querySelector('#number').textContent.startsWith('1 of 520')"
        )
        for index in (0, 257, 322, 519):
            page.select_option("#trial", str(index))
            page.wait_for_function(
                f"document.querySelector('#number').textContent.startsWith('{index + 1} of 520')"
            )
            args = page.evaluate("language[+list.value].slice(2,4)")
            plain = plan(*args)
            assert page.evaluate("z") == plain
            page.check("#surface")
            z = lit(*args)
            assert page.evaluate("z") == z and check(page) < 0.5
            if index == 0:
                page.screenshot(path=FOLDER / "surface.png")
            page.fill("#near", "-995")
            page.press("#near", "Tab")
            z["surface"][0] = -995
            assert page.evaluate("z") == z
            page.fill("#num-x", str(z["groups"][1]["x"] + 18))
            page.press("#num-x", "Tab")
            z["groups"][1]["x"] += 18
            assert page.evaluate("z") == z and check(page) < 0.5
            page.click("#undo")
            page.click("#undo")
            page.uncheck("#surface")
            assert page.evaluate("z") == plain
        page.check("#surface")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        browser.close()


if __name__ == "__main__":
    verify()
    check_regions(plan, FOLDER)
    main(plan, FOLDER)
