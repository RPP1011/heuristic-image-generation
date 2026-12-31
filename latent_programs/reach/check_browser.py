"""Compare the offline display with all underlying old and new cell bits."""

import argparse
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from .propose import ARCHIVE, PANELS, ROOT


def verify(path):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(offline=True, viewport={"width": 1060, "height": 1040})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.set_content(path.read_text())
        assert page.locator("option").count() > 80
        assert (
            page.evaluate(
                "Object.values(data).map(x=>x.rows.length).reduce((a,b)=>a+b,0)"
            )
            == 10568
        )
        page.click("#next")
        assert page.locator("#photo").input_value() == "1"
        page.click("#prev")
        assert page.locator("#photo").input_value() == "0"
        page.check("#show")
        assert page.locator("output").first.inner_text()
        page.screenshot(path=path.with_suffix(".png"), full_page=True)
        total = 0
        for split, shard in zip(PANELS, [13, 16, 14], strict=True):
            name = split + ".npz"
            with np.load(ROOT / name) as f, np.load(ARCHIVE / name) as a:
                old = np.unpackbits(a["fields"][:, 0], axis=-1)
                extra = np.unpackbits(f["added"], axis=-1)
                ids, words = f["ids"], f["names"]
            for j in (0, len(ids) // 2, len(ids) - 1):
                page.select_option("#term", str(words[j]))
                page.select_option("#photo", label=f"Photo {ids[j]} · Shard {shard}")
                actual = page.evaluate("""panels.map(([c])=>{
                    const rgba=c.getContext('2d').getImageData(0,0,32,32).data;
                    return Array.from({length:1024},(_,i)=>rgba[4*i]);
                })""")
                np.testing.assert_array_equal(
                    np.array(actual).reshape(6, 32, 32), old[j] * 24 + extra[j] * 229
                )
                total += 1
        page.set_viewport_size({"width": 385, "height": 800})
        page.select_option("#term", "refrigerator")
        assert page.evaluate("document.body.scrollWidth<=innerWidth")
        assert not errors, errors
        print(total, "trials with six maps each, desktop and narrow display")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    verify(parser.parse_args().file)
