"""Check coordinates, rendered pixels, moved regions, undo and reimport."""

from functools import partial

from playwright.sync_api import sync_playwright

from recurrence.check_browser import test

from .data import CACHE
from .studio import MODELS, build

if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        check = partial(test, browser, cache=CACHE, models=MODELS, repaint=False)
        check(build(["a tree right of an apple"], 23, CACHE / "one"), [0], 1)
        check(CACHE / "scenes.html", [0, 256, 320, 321, 519], 520)
        browser.close()
