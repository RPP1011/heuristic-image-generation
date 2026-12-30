"""Headless checks for the vocabulary inspector."""

import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright


def check():
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=shutil.which("chromium"))
        p = b.new_page(viewport={"width": 1080, "height": 1150})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.set_content(Path("evolution.html").read_text())
        assert not errors, errors
        p.locator("#atlas").screenshot(path="gradient.png")
        p.locator("#ranks").screenshot(path="vocabulary.png")
        if p.locator("#photos").is_visible():
            p.select_option("#stage", "g0")
            p.select_option("#scene", "1")
            assert p.locator("#frames canvas").count() == 4
            p.locator("#photos").screenshot(path="cache/recon.png")
        p.click("#k3_117chain")
        for j, key in [(3, 117), (2, 86), (1, 235), (0, 101)]:
            assert p.input_value("#scale") == str(j)
            assert p.input_value("#pick") == str(key)
            if j:
                p.locator("#children button").first.click()
        p.select_option("#role", "74")
        p.select_option("#pick", "0")
        p.select_option("#scale", "2")
        p.set_viewport_size({"width": 375, "height": 820})
        assert p.evaluate("document.documentElement.scrollWidth") <= 375
        assert not errors, errors
        b.close()
        print("Hierarchy, ID controls and layout passed")


if __name__ == "__main__":
    check()
