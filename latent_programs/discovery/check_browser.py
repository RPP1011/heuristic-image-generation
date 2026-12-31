"""Playwright smoke tests. In-memory, no external web page or network."""

import base64
import io

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from .corpus import CACHE
from .geometry import decode


def check(p):
    z = p.evaluate("z")
    src = p.locator("#png").get_attribute("href")
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(src.split(",")[1]))))[
        ..., :3
    ]
    return abs(decode(z).astype(int) - img).mean()


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path="/usr/bin/chromium")
        p = browser.new_page(viewport={"width": 1180, "height": 880})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)[:180]))
        p.set_content((CACHE / "geometry-editor.html").read_text())
        assert not errors, errors
        p.screenshot(path=str(CACHE / "lab.png"))
        values = []
        for key in p.evaluate("Object.keys(cases)"):
            p.select_option("#case", key)
            values.append(check(p))
        print("MAE", values, flush=True)
        p.select_option("#case", "original")
        b = p.locator("#handles").bounding_box()
        x = b["x"] + b["width"] * 50 / 192
        y = b["y"] + b["height"] * 62 / 192
        p.mouse.move(x, y)
        p.mouse.down()
        p.mouse.move(x + 28, y + 32, steps=5)
        p.mouse.up()
        assert p.evaluate("part().x") > 4
        p.click("#undo")
        assert p.evaluate("part().x") == 0
        p.click('[data-mode="parent"]')
        p.fill("#num-angle", "34")
        p.press("#num-angle", "Tab")
        assert p.evaluate("group().angle") == 34
        p.click('[data-mode="type"]')
        p.fill("#num-height", "160")
        p.press("#num-height", "Tab")
        assert p.evaluate("active().height") == 160
        p.set_viewport_size({"width": 390, "height": 850})
        assert p.evaluate("document.documentElement.scrollWidth") <= 390
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
