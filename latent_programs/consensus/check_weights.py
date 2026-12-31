"""Exercise the standalone weight inspection page and compare to Python."""

import numpy as np
from playwright.sync_api import sync_playwright

from quality.data import BASE

from .data import CACHE, ROOT
from .generate import vocabulary
from .intervene import other
from .votes import advantage
from .weights import tiles


def run():
    with np.load(BASE / "neighbors.npz") as f:
        links = f["part"].reshape(64, 8, 64)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        for path, n in [(ROOT / "weights.html", 4), (CACHE / "weights.html", 80)]:
            page = browser.new_page(
                viewport={"width": 1200, "height": 1010}, offline=True
            )
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)[:160]))
            page.set_content(path.read_text(), timeout=90000)
            assert page.locator("#word option").count() == n
            for word in (
                ["airplane", "banana"]
                if n == 4
                else ["bus", "knife", "tree", "hat", "skateboard", "zebra"]
            ):
                page.select_option("#word", word)
                k = len(vocabulary()[word]) - 1
                page.select_option("#pose", index=k)
                page.click("#jump")
                index = page.evaluate("index")
                y, x = divmod(index, 48)
                print(
                    word,
                    k,
                    index,
                    page.text_content("#where"),
                    page.input_value("#word"),
                    page.input_value("#pose"),
                    errors,
                    flush=True,
                )
                state, _, ids = vocabulary()[word][k]
                assert (
                    page.text_content("#where")
                    == f"Cell ({x}, {y})  ·  Region {ids[y, x]}"
                )
                alt = other()[word][k]
                delta = advantage(links, alt[..., 0], state[..., 0])[y, x]
                effect = page.inner_text("#effect")
                assert abs(float(effect.split("a ")[1].split()[0]) - delta) < 0.00051
                b = page.evaluate(
                    "Array.from(document.getElementById('after').getContext('2d').getImageData(0,0,4,4).data)"
                )
                patch = tiles(state)[4 * y : 4 * y + 4, 4 * x : 4 * x + 4]
                assert np.max(abs(np.array(b).reshape(4, 4, 4)[..., :3] - patch)) < 0.51
                for j in [1, 2, 3, 4, 5, 6, 0]:
                    page.select_option("#mode", index=j)
                    assert page.inner_text("#legend")
                if word == "bus":
                    page.screenshot(path=CACHE / "microscope.png", full_page=True)
                if word == "hat":
                    page.set_viewport_size({"width": 360, "height": 820})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                page.locator("#view").click(position={"x": 4, "y": 4})
                page.keyboard.press("ArrowRight")
                assert page.evaluate("index") == 1
            assert not errors, errors
            print(n, "OK", flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    run()
