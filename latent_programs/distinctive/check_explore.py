"""Verify every stored draw and the source inspector in an offline browser."""

import json

from playwright.sync_api import sync_playwright

from .data import CACHE, ROOT
from .fit import METHODS


def check(page):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.set_content((CACHE / "poses.html").read_text(), timeout=120000)

    def ready():
        page.wait_for_function(
            "document.images.length===3 && [...document.images].every(i=>i.naturalWidth===256)"
        )

    ready()
    assert page.locator("#word option").count() == 80
    assert page.locator("tbody tr").count() == 9
    page.screenshot(path=CACHE / "atlas.png", full_page=True)
    expected = json.loads((ROOT / "maps.json").read_bytes())
    entries = page.evaluate("""()=>words.map(w=>[w.word,w.draws,w.images.flat().length,
      w.poses.map(a=>a.map(p=>p.sources))])""")
    assert {e[0] for e in entries} == set(expected)
    for word, draws, n, poses in entries:
        assert n == 12 and len(draws) == 4
        for method, ids in zip(METHODS, poses, strict=True):
            for j, (trace, source) in enumerate(
                zip(expected[word][method], ids, strict=True)
            ):
                if "file" in trace:
                    assert (
                        source == trace["source_ids"]
                        and draws.count(j) == trace["singles"]
                    )
    for i in [0, 17, 63, 64, 79]:
        page.select_option("#word", str(i))
        w, draws, *_ = entries[i]
        for j, k in enumerate(draws):
            page.locator("#seed button").nth(j).click()
            ready()
            pixels = page.evaluate("""()=>[...document.querySelectorAll('canvas')].map(c=>
              c.getContext('2d').getImageData(0,0,48,48).data.filter((v,i)=>i%4===3&&v>0).length*16)""")
            assert pixels == [expected[w][m][k]["pixels"] for m in METHODS]
    page.click("#next")
    assert page.locator("#word").input_value() == "0"
    page.click("#lesson")
    assert (
        page.locator("#word").input_value() == "64"
        and page.get_by_text("Unscored lesson").count() == 3
    )
    page.set_viewport_size({"width": 375, "height": 800})
    assert page.evaluate("document.documentElement.scrollWidth<=375")
    assert not errors, errors
    print(
        "80 terms, 960 full single images, all draws and 60 displayed silhouettes checked."
    )


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        check(browser.new_page(viewport={"width": 1120, "height": 960}, offline=True))
        browser.close()
