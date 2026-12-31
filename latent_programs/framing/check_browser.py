"""Verify both versions of the paired editor with local browser rendering."""

from playwright.sync_api import sync_playwright

from affinity.generate import translate
from backdrops import mean
from backdrops.check_browser import check

from . import generate, opposite
from .studio import CACHE, build


def test(browser, path, count, indices):
    page = browser.new_page(viewport={"width": 1240, "height": 940})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:130]))
    page.set_content(path.read_text())
    assert not errors, errors
    page.wait_for_function(f"$('number').textContent.startsWith('1 of {count}')")
    if count > 1:
        page.screenshot(path=CACHE / "preview.png")
    for index in indices:
        if index:
            page.select_option("#trial", str(index))
            page.wait_for_function(
                f"$('number').textContent.startsWith('{index + 1} of {count}')"
            )
        args = page.evaluate("language[+list.value].slice(2,4)")
        target = generate.plan(*args)
        scores = [check(page, target)]
        for key, module in [
            ("prior", mean),
            ("opposite", opposite),
            ("transfer", generate),
        ]:
            page.click("#" + key)
            scores.append(check(page, module.plan(*args)))
        page.select_option("#ni", index=0)
        page.click("#region")
        x = page.evaluate("part().x")
        page.fill("#num-x", str(x + 6))
        page.press("#num-x", "Tab")
        edited = translate(target, 1, 0, 6, 0)
        scores.append(check(page, edited))
        page.click("#prior")
        scores.append(check(page, translate(mean.plan(*args), 1, 0, 6, 0)))
        page.click("#undo")
        scores.append(check(page, edited))
        print(args, max(scores), flush=True)
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        test(browser, build(CACHE / "one", ["a bridge right of a zebra"], 23), 1, [0])
        test(browser, CACHE / "scenes.html", 200, [0, 1, 67, 199])
        browser.close()
