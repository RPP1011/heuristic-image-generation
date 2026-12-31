"""Check seeded and manual bends, siblings, numeric edits, undo, JSON and pixels."""

from functools import partial

from playwright.sync_api import sync_playwright

from backdrops.check_browser import check
from recurrence.check_browser import test

from .data import CACHE
from .generate import plan
from .studio import MODELS, build


def manual(browser, path, prompt):
    page = browser.new_page(viewport={"width": 1260, "height": 1110})
    page.set_content(path.read_text())
    page.wait_for_function("$('number').textContent.startsWith('1 of 1')")
    assert page.locator("#bend").is_visible()
    before = plan(prompt, 23)
    print("seed", check(page, before), flush=True)
    for i in (1, 2):
        page.select_option("#gi", index=i)
        for c, v in zip("ABC", [20, 65, 15], strict=True):
            page.fill("#weight" + c, str(v))
        page.click("#applyBend")
        print(
            "manual",
            i,
            check(page, plan(prompt, 23, subject=i, mix=[0.2, 0.65, 0.15])),
            flush=True,
        )
        if i == 1:
            page.screenshot(path=CACHE / "manual.png", full_page=True)
        page.click("#undo")
        check(page, before)
    page.close()


if __name__ == "__main__":
    import sys

    prompt = "a tree right of an apple"
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        path = build([prompt], 23, CACHE / "one")
        manual(browser, path, prompt)
        verify = partial(test, browser, cache=CACHE, models=MODELS, repaint=False)
        verify(path, [0], 1)
        if "--one" not in sys.argv:
            verify(CACHE / "scenes.html", [0, 256, 320, 321, 519], 520)
        browser.close()
