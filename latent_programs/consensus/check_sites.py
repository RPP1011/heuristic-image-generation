"""Check the supplementary audit in an offline browser."""

from base64 import b64decode
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

from discovery.review import tasks

from .data import CACHE, ROOT
from .studio import MODELS


def run():
    ids = {(t[0], s): k for k, (_, t, s) in tasks().items() if len(t) == 1}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        for path, n in [(ROOT / "example.html", 4), (CACHE / "subjects.html", 80)]:
            page = browser.new_page(
                viewport={"width": 1100, "height": 1000}, offline=True
            )
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)[:160]))
            page.set_content(path.read_text(), timeout=90000)
            assert page.locator("#term option").count() == n
            page.click("#prev")
            page.click("#next")
            assert page.input_value("#term") == "airplane"
            cases = [("airplane", 1049), ("apple", 5821)]
            if n == 80:
                cases += [("bus", 2671), ("mouse", 5821), ("hat", 1049), ("fork", 1049)]
            for w, s in cases:
                page.select_option("#term", w)
                page.select_option("#seed", str(s))
                k = ids[w, s]
                assert k in page.inner_text("#meta")
                for i, m in enumerate(MODELS):
                    img = page.locator("article img:first-of-type").nth(i)
                    with ZipFile(m.ROOT / "images.zip") as f:
                        assert b64decode(
                            img.get_attribute("src").split(",")[1]
                        ) == f.read(k + ".png")
                if w == "bus":
                    assert "81.1% with all three votes" in page.inner_text("#grid")
                    page.screenshot(path=CACHE / "source-view.png", full_page=True)
                if w == "hat":
                    assert "No comparable labels" in page.inner_text("#meta")
                    page.set_viewport_size({"width": 360, "height": 820})
                for j in [1, 2, 3, 0]:
                    page.select_option("#mode", index=j)
                    page.wait_for_function(
                        "Array.from(document.images).every(im=>im.complete && im.naturalWidth>0)"
                    )
                    assert page.evaluate(
                        "document.documentElement.scrollWidth<=innerWidth"
                    )
                    assert page.locator("img.trace").count() == 3
            assert not errors, errors
            print(path, len(cases), flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    run()
