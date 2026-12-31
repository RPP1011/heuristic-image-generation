"""Run a numerical and layout check against an entirely offline page."""

import json

import numpy as np
from playwright.sync_api import sync_playwright

from .data import CACHE, ROOT


def run():
    rows = json.loads((ROOT / "band-rows.json").read_bytes())
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        for tiny in [True, False]:
            page = browser.new_page(
                viewport={"width": 390 if tiny else 1200, "height": 1020}, offline=True
            )
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.set_content(
                ((ROOT if tiny else CACHE) / "explore.html").read_text(),
                timeout=90000,
            )
            page.wait_for_function(
                "document.getElementById('surface').dataset.ready==='1'"
            )
            assert page.locator("#word option").count() == (4 if tiny else 64)
            if not tiny:
                page.screenshot(path=str(CACHE / "inspector.png"), full_page=True)
            for version, (key, w, k) in enumerate(
                [
                    ("previous", "airplane", 0),
                    ("paths", "banana" if tiny else "zebra", 1),
                ],
                1,
            ):
                if version == 2:
                    page.select_option("#word", w)
                    page.select_option("#alignment", key)
                    page.select_option("#pose", str(k))
                    page.wait_for_function(
                        "document.getElementById('surface').dataset.ready==='4'"
                    )
                for b in range(3):
                    page.select_option("#band", index=b)
                    page.select_option("#assign", index=1)
                    expected = rows[key][w][k]["bands"][b]
                    actual = page.locator("#stats b").all_text_contents()
                    np.testing.assert_allclose(
                        [float(v[:-1]) for v in actual[:2]],
                        100 * np.array(expected[:2]),
                        atol=0.0051,
                    )
                page.locator("#mass").click(position={"x": 26, "y": 31})
                assert page.locator("#detail tr").count() == 3
                assert page.evaluate(
                    "()=>[0,1,2].every(i=>actual(index,i).reduce((a,b)=>a+b)===4096)"
                )
                assert page.evaluate("document.body.scrollWidth<=innerWidth")
            page.click("#motionTab")
            page.wait_for_function(
                "document.getElementById('motion').dataset.ready==='1'"
            )
            for i, name in enumerate(["spair", "clips"]):
                if i:
                    page.select_option("#set", "clips")
                    page.wait_for_function(
                        "document.getElementById('motion').dataset.ready==='3'"
                    )
                page.click("#next")
                page.wait_for_function(
                    "document.getElementById('motion').dataset.ready==='"
                    + str(i * 2 + 2)
                    + "'"
                )
                page.select_option("#control", index=2)
                page.locator("#arrows canvas").last.click()
                actual = page.evaluate("Array.from(flows)")
                with (
                    np.load(ROOT / (name + ".npz")) as f,
                    np.load(ROOT / (name + "-gaps.npz")) as g,
                ):
                    expected = np.stack([f["delta"][1, -1], *g["delta"][1]])
                np.testing.assert_array_equal(actual, expected.ravel())
                assert page.evaluate("document.body.scrollWidth<=innerWidth")
                if not tiny and not i:
                    page.screenshot(path=str(CACHE / "vectors.png"), full_page=True)
            assert not errors, errors
            print("verified", tiny, flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    run()
