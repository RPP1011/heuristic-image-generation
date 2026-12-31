"""Check offline edits and numerical agreement between JavaScript and Python."""

import numpy as np
from playwright.sync_api import sync_playwright

from .code import decode
from .data import CACHE, ROOT
from .field import infer


def check(page, *, direct=False):
    problem, z = page.evaluate("()=>[problem,z]")
    if not direct:
        expected = infer(problem)
        a, b = np.asarray(z["tokens"]), np.asarray(expected["tokens"])
        if not np.array_equal(a, b):
            print(
                "different",
                np.sum(a != b, axis=(0, 1)),
                abs(decode(z).astype(int) - decode(expected)).max(),
                flush=True,
            )
            assert np.array_equal(decode(z), decode(expected))
    raw = page.evaluate("()=>Array.from(ctx.getImageData(0,0,256,256).data)")
    rgb = np.array(raw).reshape(256, 256, 4)[..., :3]
    assert np.array_equal(rgb, decode(z))
    return z


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1280, "height": 1000}, offline=True)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_content((ROOT / "studio.html").read_text())
        assert not errors, errors
        for i in range(8):
            page.select_option("#list", str(i))
            z = check(page)
            print(i, flush=True)
            if i == 0:
                page.screenshot(path=CACHE / "desktop.png", full_page=True)
                page.locator("#entities button").nth(2).click()
                page.fill("input[aria-label='X value']", "78")
                page.press("input[aria-label='X value']", "Enter")
                assert z != check(page)
                page.click("#undo")
                assert z == check(page)
                page.select_option("#scope", "region")
                page.evaluate("()=>{push();move(12,-5);refresh()}")
                check(page)
                page.select_option("#scope", "token")
                page.evaluate("()=>{tile=[25,32];controls()}")
                page.fill("input[aria-label='Red value']", "31")
                page.press("input[aria-label='Red value']", "Enter")
                check(page, direct=True)
                page.click("#reset")
                assert check(page) == z
        page.set_viewport_size({"width": 390, "height": 855})
        page.screenshot(path=CACHE / "mobile.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    run()
