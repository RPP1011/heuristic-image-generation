"""Check offline fit switching, editing and replay against the shared Python decoder."""

import json

from playwright.sync_api import sync_playwright

from affinity.generate import translate
from backdrops.check_browser import check

from .studio import CACHE, MODELS, build


def test(browser, path, indices, count, *, cache=CACHE, models=MODELS, repaint=False):
    page = browser.new_page(viewport={"width": 1260, "height": 960})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:155]))
    page.set_content(path.read_text(), timeout=120000)
    page.wait_for_function(f"$('number').textContent.startsWith('1 of {count}')")
    if count > 1:
        page.screenshot(path=cache / "preview.png")
    for index in indices:
        if index:
            page.select_option("#trial", str(index))
            page.wait_for_function(
                f"$('number').textContent.startsWith('{index + 1} of {count}')"
            )
        args = page.evaluate("language[+list.value].slice(2,4)")
        scores = []
        for i in (0, 1, 2):
            page.evaluate("()=>{window.oldState=z;window.renderToken=token}")
            page.select_option("#fit", str(i))
            page.wait_for_function("token>window.renderToken && window.oldState!==z")
            z = models[i].plan(*args)
            scores.append(check(page, z))
        page.select_option("#ni", index=0)
        page.click("#region")
        x = page.evaluate("part().x")
        page.fill("#num-x", str(x + 6))
        page.press("#num-x", "Tab")
        expected = translate(z, 1, 0, 6, 0)
        scores.append(check(page, expected))
        if repaint:
            previous = translate(models[1].plan(*args), 1, 0, 6, 0)
            page.click("#applyPrior")
            scores.append(check(page, previous))
            page.click("#applyGradient")
            scores.append(check(page, expected))
            page.click("#undo")
            scores.append(check(page, previous))
            page.click("#undo")
            scores.append(check(page, expected))
        page.click("#undo")
        scores.append(check(page, z))
        page.set_input_files(
            "#upload",
            {
                "name": "edit.json",
                "mimeType": "application/json",
                "buffer": json.dumps(expected).encode(),
            },
        )
        page.wait_for_function("$('case').value==='imported'")
        scores.append(check(page, expected))
        if repaint:
            assert page.locator("#material").is_hidden()
        print(args, max(scores), flush=True)
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        test(browser, build(["a tree right of an apple"], 23, CACHE / "one"), [0], 1)
        test(browser, CACHE / "scenes.html", [0, 256, 320, 321, 519], 520)
        browser.close()
