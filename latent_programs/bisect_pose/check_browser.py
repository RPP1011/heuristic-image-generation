"""Offline pixel tests against Python for the interactive geometry inspector."""

import base64
import io
import json

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from affinity.generate import translate
from discovery.geometry import decode

from .inverse import STEP, exchange
from .scene import CACHE, ROOT


def state(name):
    return json.loads((ROOT / "states" / (name + ".json")).read_bytes())


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1190, "height": 1070}, offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:190]))
        page.set_content((ROOT / "inspect.html").read_text())
        page.wait_for_function(
            "!document.getElementById('report').textContent.startsWith('Loading')"
        )
        assert page.locator("#download").get_attribute("href"), (
            errors,
            page.locator("#report").inner_text(),
        )

        def check(expected):
            scene = page.evaluate(
                "async()=>await (await fetch(document.getElementById('download').href)).json()"
            )
            assert scene == expected
            url = page.locator("#png").get_attribute("href")
            raw = base64.b64decode(url.split(",")[1])
            img = np.asarray(Image.open(io.BytesIO(raw)))[..., :3]
            err = abs(decode(expected).astype(int) - img).mean()
            assert err < 0.5, err
            return float(err)

        results = [check(state("zebra-00"))]
        page.screenshot(path=CACHE / "editor.png")
        page.click("#all")
        results.append(check(state("zebra-11")))
        for w in ("zebra", "bird"):
            page.select_option("#route", w + "Bands")
            results.append(check(state(w + "-order-00")))
            page.click("#all")
            results.append(check(state(w + "-order-02")))
        page.select_option("#route", "forward")
        results.append(check(state("0000")))
        page.locator("#toggles input").nth(1).check()
        results.append(check(state("0100")))
        page.click("#all")
        original = state("1111")
        results.append(check(original))
        page.select_option("#route", "inverse")
        page.locator("#toggles input").nth(3).check()
        results.append(check(exchange(original, state("recovered"), "0001")))
        page.click("#all")
        page.check("#move")
        results.append(check(state("recovered-moved")))
        page.select_option("#route", "twins")
        page.check("#move")
        results.append(check(state("moved")))
        page.click("#all")
        results.append(check(state("twin-moved")))
        page.uncheck("#move")
        x = page.input_value("#num-x")
        page.fill("#num-x", str(int(x) + STEP[0]))
        page.press("#num-x", "Tab")
        k = json.loads((ROOT / "inverse.json").read_bytes())["anchor"]
        results.append(check(translate(state("twin"), 1, k, STEP[0], 0)))
        page.click("#undo")
        results.append(check(state("twin")))
        page.set_viewport_size({"width": 375, "height": 840})
        for name in ["frisbee", "laptop"]:
            page.select_option("#route", name)
            results.append(check(state(name + "-paint-00")))
            page.locator("#toggles input").nth(1).check()
            results.append(check(state(name + "-paint-01")))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=CACHE / "mobile.png")
        print(len(results), max(results), errors, flush=True)
        assert not errors
        browser.close()


if __name__ == "__main__":
    run()
