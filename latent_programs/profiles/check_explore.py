"""Check the local outline atlas against every stored probability map and score."""

import json

import numpy as np
from playwright.sync_api import sync_playwright

from .data import CACHE, ROOT


def check(page):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.set_content((CACHE / "outlines.html").read_text(), timeout=120000)
    page.wait_for_function(
        "document.querySelectorAll('#photos img').length===4 && [...document.images].every(i=>i.naturalWidth===256)"
    )
    assert (
        page.locator("#word option").count() == 80
        and page.locator("#maps figure").count() == 6
    )
    page.screenshot(path=CACHE / "atlas.png", full_page=True)
    with np.load(ROOT / "predictions.npz") as f:
        expected = dict(zip(f["words"], f["forecasts"], strict=True))
    entries = page.evaluate(
        """()=>words.map(w=>[w.word,w.scores[0]?.instances||0,w.scores[1]?.instances||0,w.images.flat().length])"""
    )
    a, b = [
        json.loads((ROOT / n).read_bytes())["instances"]
        for n in ["scores.json", "lvis.json"]
    ]
    assert [sum(row[i] for row in entries) for i in [1, 2, 3]] == [a, b, 960]
    assert set(expected) == {e[0] for e in entries}
    for index in [0, 17, 63, 64, 65, 79]:
        page.select_option("#word", str(index))
        word = entries[index][0]
        page.wait_for_function("w=>current.word===w", arg=word)
        assert page.evaluate("()=>Array.from(cells)") == expected[word].ravel().tolist()
    page.click("#next")
    assert page.locator("#word").input_value() == "0"
    page.click("#lesson")
    assert page.locator("#word").input_value() == "64"
    assert page.locator(".score").first.inner_text() == "Unscored"
    page.select_option(
        "#word", str(next(i for i, row in enumerate(entries) if i >= 64 and row[2]))
    )
    page.select_option("#dataset", index=1)
    assert "error" in page.locator(".score").first.inner_text()
    page.select_option("#metric", index=2)
    assert "overlap" in page.locator(".score").first.inner_text()
    page.locator("canvas").nth(3).click(position={"x": 16, "y": 18})
    assert page.evaluate("x<20 && y<20")
    for i in range(3):
        page.select_option("#fit", index=i)
        page.wait_for_function("[...document.images].every(i=>i.naturalWidth===256)")
    page.set_viewport_size({"width": 375, "height": 800})
    assert page.evaluate("document.documentElement.scrollWidth<=375")
    assert not errors, errors
    print("80 terms, 960 previews, 6 maps each. Desktop and mobile widths passed.")


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        check(browser.new_page(viewport={"width": 1140, "height": 960}, offline=True))
        browser.close()
