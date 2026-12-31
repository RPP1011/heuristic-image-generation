"""Optional offline smoke test using Playwright and Chromium."""

import json
import shutil
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from rule_program import SCALES, Generator


def check():
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=shutil.which("chromium"))
        page = b.new_page(viewport={"width": 1200, "height": 980})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_content(Path("rule_explorer.html").read_text())
        assert page.locator("#D").inner_text() == "F9"
        for scale, r in enumerate(SCALES):
            page.select_option("#radius", str(scale))
            for depth in (0, 2, 4):
                page.select_option("#depth", str(depth))
                result = page.evaluate("steps.at(-1).prob")
                ref = Generator(r, depth).explain(6, 6, 9)["distribution"]
                np.testing.assert_allclose(result, ref, atol=1e-7)
        page.click("#failure")
        assert page.locator("#D").inner_text() == "F2"
        page.click("#next")
        page.locator("#trace button").first.click()
        with page.expect_download() as download:
            page.click("#save")
        saved = json.loads(download.value.path().read_text())
        np.testing.assert_allclose(
            saved["distribution"],
            Generator().explain(*saved["context"])["distribution"],
            atol=1e-7,
        )
        page.set_viewport_size({"width": 375, "height": 740})
        assert page.evaluate("document.documentElement.scrollWidth") <= 375
        assert not errors, errors
        b.close()
        print("Rule explorer parity and export passed")


if __name__ == "__main__":
    check()
