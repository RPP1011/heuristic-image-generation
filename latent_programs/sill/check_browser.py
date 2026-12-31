"""Browser parity for all stages and a manual edit. Run from latent_programs."""

import json
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from .assess import OUT
from .program import render


def verify(page):
    program, pixels = page.evaluate("()=>[active,Array.from(frame.data)]")
    canvas = np.array(pixels).reshape(256, 256, 4)[..., :3]
    assert np.array_equal(canvas, render(program))
    return program


if __name__ == "__main__":
    Path("cache/sill").mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(offline=True, viewport={"width": 1060, "height": 950})
        page.set_content((OUT / "inspect.html").read_text())
        page.wait_for_selector("nav button")
        page.screenshot(path="cache/sill/desktop.png", full_page=True)
        for i in range(5):
            page.locator("nav button").nth(i).click()
            verify(page)
            print(
                i,
                page.locator("#err1").inner_text(),
                page.locator("#err2").inner_text(),
                flush=True,
            )
        page.click("#band")
        page.evaluate("()=>{$('dy').value=5;$('amount').value=-45;draw()}")
        p = verify(page)
        with page.expect_download() as save:
            page.click("#save")
        assert json.loads(save.value.path().read_text()) == p
        page.click("#reset")
        assert verify(page) == json.loads((OUT / "shade.json").read_text())
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        browser.close()
