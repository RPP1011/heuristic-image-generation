"""Optional headless parity check with Playwright and Chromium installed."""

import shutil

import numpy as np
from playwright.sync_api import sync_playwright

from compositions import Compositions
from program import ROOT, Model


def check():
    m = Model()
    g = Compositions(m)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_content((ROOT / "inspector.html").read_text())
        code = m.generate("sky", 11)[0]
        for slot in [0, 1, 31, 277, 528, 761, 1023]:
            result = page.evaluate("(i)=>{selected=i;draw();return latest}", slot)
            ref = g.inspect(code, slot // 32, slot % 32)
            for k in ("hand", "original", "heads"):
                np.testing.assert_allclose(result[k], ref[k], atol=2e-6)
            np.testing.assert_allclose(result["multi"], ref["multiscale"], atol=2e-6)
            np.testing.assert_allclose(
                result["maps"], ref["maps"].reshape(4, -1), atol=2e-6
            )
        page.locator("#copy").click()
        page.locator("#sample").select_option("5")
        for scale in ("0", "1", "2"):
            page.locator("#span").select_option(scale)
            for cmd in ("paste", "stamp"):
                page.locator("#" + cmd).click()
                msg = page.locator("#effect").inner_text()
                assert "· 0 outside" in msg and "· 0 pixels" not in msg, msg
        for method in ["hand", "original", "multi"]:
            page.locator("#method").select_option(method)
            page.locator("#repair").click()
        page.set_viewport_size({"width": 375, "height": 760})
        assert page.evaluate("document.documentElement.scrollWidth") <= 375
        assert not errors, errors
        browser.close()
        print("Browser votes, interventions and layout passed")


if __name__ == "__main__":
    check()
