"""Check transfer of the exported manual code to the normal decoder."""

import json
import shutil
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from predict import library
from vocabulary import decode


def check():
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=shutil.which("chromium"))
        page = b.new_page(viewport={"width": 1090, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_content(Path("manual_case.html").read_text())
        assert "37.36" in page.inner_text("#customText")
        page.locator("#result").screenshot(path="cache/manual.png")
        for button in [
            "#bestBtn",
            "#observed",
            "#predicted",
            "#manual",
            "#tiles button:nth-child(4)",
        ]:
            page.click(button)
            image = np.array(page.evaluate("current.image")).reshape(16, 16)
            with page.expect_download() as dl:
                page.click("#export")
            code = json.loads(dl.value.path().read_text())
            assert len(code["bits"]) == 117
            ref = decode(code["bits"], library("joint")[:3], 16)[..., 0]
            np.testing.assert_allclose(ref, image, atol=4e-5)
        page.set_viewport_size({"width": 375, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth") <= 375
        assert not errors, errors
        b.close()
        print("Five decoder exports matched")


if __name__ == "__main__":
    check()
