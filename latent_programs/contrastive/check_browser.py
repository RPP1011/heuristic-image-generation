"""Check the editor state and actual pixels, role counts and bend fields across fits."""

import json
from functools import partial

from playwright.sync_api import sync_playwright

from backdrops.check_browser import check
from recurrence.check_browser import test

from .data import CACHE
from .shape import MODELS, plan
from .studio import build


def manual(browser, path, *, models=MODELS, planner=plan, cache=CACHE):
    page = browser.new_page(viewport={"width": 1290, "height": 1070}, offline=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:190]))
    page.set_content(path.read_text())
    page.wait_for_function("$('number').textContent.startsWith('1 of 1')")
    args = page.evaluate("language[0].slice(2,4)")
    assert page.locator("#why canvas").count() == 6
    assert page.locator("#why table tr").count() == 8
    for i, m in enumerate(models):
        page.evaluate("()=>window.before=token")
        page.select_option("#fit", str(i))
        page.wait_for_function(
            "token>window.before && !document.querySelector('#bend').hidden"
        )
        before = m.plan(*args)
        errors_rgb = [check(page, before)]
        assert page.locator("#why .active").count() == 2
        for subject in (1, 2):
            page.select_option("#gi", index=subject)
            for name, v in zip("ABC", [20, 65, 15], strict=True):
                page.fill("#weight" + name, str(v))
            page.click("#applyBend")
            new = planner(*args, subject=subject, fit=i, mix=[0.2, 0.65, 0.15])
            errors_rgb.append(check(page, new))
            if i == 2 and subject == 2:
                page.screenshot(path=cache / "manual.png", full_page=True)
            page.click("#undo")
            errors_rgb.append(check(page, before))
        print("fit", i, max(errors_rgb), flush=True)
    page.set_input_files(
        "#upload",
        {
            "name": "bent.json",
            "mimeType": "application/json",
            "buffer": json.dumps(new).encode(),
        },
    )
    page.wait_for_function("$('case').value==='imported'")
    assert page.locator("#evidence").is_hidden() and page.locator("#bend").is_hidden()
    check(page, new)
    assert not errors, errors
    page.close()


def main(models=MODELS, planner=plan, cache=CACHE, make=build):
    import sys

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        verify = partial(test, browser, cache=cache, models=models, repaint=False)
        if "--full" not in sys.argv:
            path = make(["a tree right of an apple"], 23, cache / "one")
            manual(browser, path, models=models, planner=planner, cache=cache)
            verify(path, [0], 1)
        if "--one" not in sys.argv:
            verify(cache / "scenes.html", [0, 256, 320, 321, 519], 520)
        browser.close()


if __name__ == "__main__":
    main()
