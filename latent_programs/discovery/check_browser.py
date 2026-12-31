"""Playwright smoke tests. In-memory, no external web page or network."""

import base64
import io
import json

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from .corpus import CACHE
from .generate import plan
from .geometry import decode


def check(p):
    z = p.evaluate("z")
    src = p.locator("#png").get_attribute("href")
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(src.split(",")[1]))))[
        ..., :3
    ]
    return abs(decode(z).astype(int) - img).mean()


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path="/usr/bin/chromium")
        p = browser.new_page(viewport={"width": 1180, "height": 880})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)[:180]))
        p.set_content((CACHE / "geometry-editor.html").read_text())
        assert not errors, errors
        p.screenshot(path=str(CACHE / "lab.png"))
        values = []
        for key in p.evaluate("Object.keys(cases)"):
            p.select_option("#case", key)
            values.append(check(p))
        print("MAE", values, flush=True)
        p.select_option("#case", "original")
        b = p.locator("#handles").bounding_box()
        x = b["x"] + b["width"] * 50 / 192
        y = b["y"] + b["height"] * 62 / 192
        p.mouse.move(x, y)
        p.mouse.down()
        p.mouse.move(x + 28, y + 32, steps=5)
        p.mouse.up()
        assert p.evaluate("part().x") > 4
        edited = p.locator("#png").get_attribute("href")
        p.select_option("#compare", "delta")
        assert p.locator("#png").get_attribute("href") == edited
        assert p.evaluate("$('pic').toDataURL()") != edited
        assert p.evaluate("""() => {
            const a=$('pic').getContext('2d').getImageData(0,0,z.side,z.side).data;
            let count=0;
            for(let i=0;i<a.length;i+=4)if(a[i]===240)count++;
            return count>0&&$('diff').textContent.startsWith(count.toLocaleString()+' pixels');
        }""")
        p.select_option("#compare", "original")
        assert p.locator("#png").get_attribute("href") == edited
        p.select_option("#compare", "edited")
        assert p.evaluate("$('pic').toDataURL()") == edited
        p.click("#undo")
        assert p.evaluate("part().x") == 0
        p.click('[data-mode="parent"]')
        p.fill("#num-angle", "34")
        p.press("#num-angle", "Tab")
        assert p.evaluate("group().angle") == 34
        p.click('[data-mode="type"]')
        p.fill("#num-height", "160")
        p.press("#num-height", "Tab")
        assert p.evaluate("active().height") == 160
        assert max(values) < 0.05
        for prompt, seed in [
            ("boat above water", 23),
            ("car", 4),
            ("hat left of train", 175),
            ("bridge", 111),
        ]:
            p.fill("#prompt", prompt)
            p.fill("#seed", str(seed))
            p.click("#textform button")
            assert not p.locator("#err").inner_text(), p.locator("#err").inner_text()
            assert p.evaluate("z") == plan(prompt, seed), prompt
            mae = check(p)
            print(prompt, mae, flush=True)
            assert mae < 0.5
        # A very small part's center used to be swallowed by its corner handles.
        p.click('[data-mode="one"]')
        p.evaluate("""() => {
            let n=part();
            n.x=n.y=0;
            n.width=n.height=2;
            ui();
        }""")
        x, y = p.evaluate("""() => {
            const rect=$('handles').getBoundingClientRect(),g=group();
            return [rect.x+rect.width*g.x/z.side,rect.y+rect.height*g.y/z.side];
        }""")
        p.mouse.move(x, y)
        p.mouse.down()
        p.mouse.move(x + 22, y + 3, steps=3)
        p.mouse.up()
        assert p.evaluate("part().x > 0 && !part().warp")
        saved = p.evaluate("async () => await (await fetch($('download').href)).json()")
        png = p.locator("#png").get_attribute("href")
        p.click("#reset")
        p.set_input_files(
            "#upload",
            {
                "name": "test.json",
                "mimeType": "application/json",
                "buffer": json.dumps(saved).encode(),
            },
        )
        p.wait_for_function("$('case').value === 'imported'")
        assert p.evaluate("z") == saved
        assert p.locator("#png").get_attribute("href") == png
        p.set_viewport_size({"width": 390, "height": 850})
        assert p.evaluate("document.documentElement.scrollWidth") <= 390
        assert not errors, errors
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)[:200]))
        page.set_content((CACHE / "blind.html").read_text())
        page.fill("#name", "test_visitor")
        page.click("#start button")
        page.click("#unclear")
        assert page.locator("#status").inner_text() == "1 / 520"
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
