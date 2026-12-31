"""Compare browser predictions, token edits and actual canvas pixels with Python."""

import json
from http.server import HTTPServer
from threading import Thread

import numpy as np
from playwright.sync_api import sync_playwright

from confluence.code import decode
from confluence.studio import handler

from .data import CACHE, ROOT
from .data import MODES as OPTIONS
from .generate import plan, solve_program
from .studio import row


def check(page, direct=False):
    p, z, pixels = json.loads(
        page.evaluate(
            "JSON.stringify([problem,z,Array.from(ctx.getImageData(0,0,256,256).data)])"
        )
    )
    a = np.array(pixels).reshape(256, 256, 4)[..., :3]
    assert np.array_equal(decode(z), a)
    if not direct:
        expected = solve_program(p)
        err = abs(a - decode(expected).astype(int))
        if z != expected:
            print(
                "delta",
                np.sum(
                    np.array(z["tokens"]) != np.array(expected["tokens"]), axis=(0, 1)
                ),
                err.max(),
                err.mean(),
                flush=True,
            )
        assert err.mean() < 0.05
    return z


def run():
    CACHE.mkdir(exist_ok=True)
    html = (ROOT / "studio.html").read_text()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1280, "height": 1050}, offline=True)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_content(html)
        assert not errors, errors
        for i in range(4):
            page.select_option("#list", str(i))
            for opt in OPTIONS:
                page.select_option("#encoder", opt)
                z = check(page)
                print(i, opt, flush=True)
            if i == 0:
                page.screenshot(path=CACHE / "overview.png", full_page=True)
                page.locator("#entities button").nth(2).click()
                page.fill("input[aria-label='X value']", "78")
                page.press("input[aria-label='X value']", "Enter")
                assert check(page) != z
                page.click("#undo")
                assert check(page) == z
                page.select_option("#scope", "region")
                page.click("#remove")
                assert check(page) != z
                page.click("#undo")
                assert check(page) == z
                page.evaluate("()=>{push();move(12,-5);refresh()}")
                u = check(page)
                assert u != z
                page.select_option("#scope", "token")
                page.evaluate("()=>{tile=[25,32];controls()}")
                new = (u["tokens"][32][25][0] + 15) % 32
                page.fill("input[aria-label='Red value']", str(new))
                page.press("input[aria-label='Red value']", "Enter")
                q = check(page, direct=True)
                u["tokens"][32][25][0] = new
                assert u == q
                page.click("#reset")
                assert check(page) == z
        page.set_viewport_size({"width": 390, "height": 855})
        page.screenshot(path=CACHE / "mobile.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        page.close()
        with HTTPServer(("127.0.0.1", 0), handler(html, planner=row)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                page = browser.new_page()
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                text = (
                    "A white bear below a blue airplane. A red clock right of the bear."
                )
                page.fill("#prompt", text)
                page.click("#promptform button")
                page.wait_for_function("rows.length===5 && index===4")
                assert check(page) == plan(text, 1049)
                page.fill("#prompt", "a luminous cat")
                page.click("#promptform button")
                page.wait_for_function(
                    "document.getElementById('status').textContent.includes('luminous')"
                )
                assert not errors, errors
                page.close()
            finally:
                server.shutdown()
                thread.join()
        browser.close()


if __name__ == "__main__":
    run()
