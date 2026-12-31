"""Cross-check optional shape changes, alternate paint, undo and replay offline."""

import json

from playwright.sync_api import sync_playwright

from backdrops.check_browser import check

from .data import CACHE
from .shape import plan
from .studio import build, programs


def verify(browser, path, indices):
    page = browser.new_page(viewport={"width": 1300, "height": 1120}, offline=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))
    page.set_content(path.read_text(), timeout=120000)
    page.wait_for_function("$('number').textContent.startsWith('1 of ')")
    for i in indices:
        if i:
            page.select_option("#trial", str(i))
            page.wait_for_function(f"$('number').textContent.startsWith('{i + 1} of ')")
        args = page.evaluate("language[+list.value].slice(2,4)")
        _, _, z = programs(*args)
        scores = [check(page, z)]
        for subject in range(1, len(z["groups"])):
            page.select_option("#gi", index=subject)
            assert page.locator("#bend").is_visible()
            for c, v in zip("ABC", [20, 65, 15], strict=True):
                page.fill("#weight" + c, str(v))
            page.click("#applyBend")
            target = plan(*args, subject=subject, mix=[0.2, 0.65, 0.15])
            scores.append(check(page, target))
            page.click("#applyPrior")
            prior = plan(*args, material=1, subject=subject, mix=[0.2, 0.65, 0.15])
            scores.append(check(page, prior))
            if len(indices) == 1 and subject == 1:
                page.screenshot(path=CACHE / "manual.png", full_page=True)
            page.click("#undo")
            scores.append(check(page, target))
            page.click("#undo")
            scores.append(check(page, z))
        page.set_input_files(
            "#upload",
            {
                "name": "bend.json",
                "mimeType": "application/json",
                "buffer": json.dumps(target).encode(),
            },
        )
        page.wait_for_function("$('case').value==='imported'")
        scores.append(check(page, target))
        assert page.locator("#bend").is_hidden()
        print(args, max(scores), flush=True)
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        verify(browser, build(["a tree right of an apple"], 23, CACHE / "mesh"), [0])
        verify(browser, CACHE / "shapes.html", [0, 256, 320, 321, 519])
        browser.close()
