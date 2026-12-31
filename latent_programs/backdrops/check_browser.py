"""Check an offline copy of the five-condition geometry editor."""

import base64
import io
import json
from collections import Counter

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from affinity.generate import translate
from discovery.geometry import decode
from referents import generate as previous

from . import direct, generate, guided, mean, uniform
from .data import CACHE, ROOT


def check(page, expected):
    assert json.loads(page.evaluate("JSON.stringify(z)")) == expected
    url = page.locator("#png").get_attribute("href")
    raw = base64.b64decode(url.split(",")[1])
    img = np.asarray(Image.open(io.BytesIO(raw)))[..., :3]
    err = abs(decode(expected).astype(int) - img).mean()
    assert err < 0.5, err
    return float(err)


def main():
    rows = json.loads((ROOT / "rows.json").read_text())
    largest = max(rows, key=lambda k: rows[k]["parts"])
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1240, "height": 970})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:180]))
        page.set_content((CACHE / "scenes.html").read_text())
        page.wait_for_function("$('number').textContent.startsWith('1 of 520')")
        page.screenshot(path=CACHE / "preview.png")
        last = page.evaluate("k=>language.findIndex(row=>row[0]===k)", largest)
        assert last >= 0
        for index in [0, 257, 322, 519, last]:
            page.select_option("#trial", str(index))
            page.wait_for_function(
                f"$('number').textContent.startsWith('{index + 1} of 520')"
            )
            args = page.evaluate("language[+list.value].slice(2,4)")
            z = guided.plan(*args)
            values = [check(page, z)]
            for name, model in [
                ("previous", previous),
                ("mean", mean),
                ("sample", generate),
                ("uniform", uniform),
                ("guided", guided),
            ]:
                page.click("#" + name)
                values.append(check(page, model.plan(*args)))
            page.check("#direct")
            values.append(check(page, direct.plan(*args)))
            page.click("#undo")
            assert not page.is_checked("#direct")
            print(index, *args, "max MAE", max(values), flush=True)
        assert sum(len(g["parts"]) for g in z["groups"]) == rows[largest]["parts"]
        labels = z["groups"][1]["regions"]
        node = labels.index(Counter(labels).most_common(1)[0][0])
        page.select_option("#ni", index=node)
        page.click("#region")
        x = page.evaluate("part().x")
        page.fill("#num-x", str(x + 8))
        page.press("#num-x", "Tab")
        moved = translate(z, 1, node, 8, 0)
        check(page, moved)
        page.click("#previous")
        old = translate(previous.plan(*args), 1, node, 8, 0)
        check(page, old)
        page.click("#guided")
        check(page, moved)
        page.click("#undo")
        check(page, old)
        page.click("#undo")
        check(page, moved)
        saved = page.evaluate("async()=>await (await fetch($('download').href)).text()")
        assert json.loads(saved) == moved
        page.select_option("#gi", index=0)
        page.click("#previous")
        assert page.locator("#ni option").count() == 1024
        page.click("#undo")
        assert page.locator("#ni option").count() == 4096
        page.click("#reset")
        page.set_input_files(
            "#upload",
            {
                "name": "edit.json",
                "mimeType": "application/json",
                "buffer": saved.encode(),
            },
        )
        page.wait_for_function("$('case').value==='imported'")
        assert page.is_disabled("#previous")
        check(page, moved)
        page.set_viewport_size({"width": 390, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        assert not errors, errors
        print("Edited and replayed", largest, rows[largest]["parts"], flush=True)
        browser.close()


if __name__ == "__main__":
    main()
