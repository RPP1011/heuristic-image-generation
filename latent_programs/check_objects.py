"""Compare decoded gallery canvases and exported bits with the Python codec."""

import json
import shutil

import numpy as np
from playwright.sync_api import sync_playwright

from objects import ROOT, render, streams


def check():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        p = browser.new_page(viewport={"width": 1000, "height": 1100})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.set_content((ROOT / "objects.html").read_text())
        assert not errors, errors
        for selector, name in [("#sheet", "objects"), ("#test", "sailboat")]:
            p.locator(selector).screenshot(path=str(ROOT / f"{name}.png"))
        for name, bits in streams().items():
            pixels = p.evaluate(
                'k=>Array.from(decode(k).canvas.getContext("2d").getImageData(0,0,128,128).data)',
                name,
            )
            np.testing.assert_array_equal(
                np.array(pixels).reshape(128, 128, 4)[:, :, :3], render(bits)
            )
        for key in ["red", "amber", "flash"]:
            p.check("#" + key)
        p.click("#screen")
        assert "levels" in p.inner_text("#panel")
        with p.expect_download() as download:
            p.click("#save")
        code = json.loads(download.value.path().read_text())
        assert code["bits"] == streams()["Camera 7"]
        p.click("#strict")
        p.select_option("#mode", "base")
        assert np.unique(
            render(p.evaluate("active.bits")).reshape(-1, 3), axis=0
        ).shape == (1, 3)
        p.set_viewport_size({"width": 375, "height": 800})
        assert p.evaluate("document.documentElement.scrollWidth") <= 375
        assert not errors, errors
        browser.close()
        print(
            "All 14 programs, combined edit, JSON export, constant control and mobile layout passed"
        )


if __name__ == "__main__":
    check()
