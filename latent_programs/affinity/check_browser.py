"""Verify the region controls, numeric and pointer edits, and JSON replay offline."""

import json
from collections import Counter

from playwright.sync_api import sync_playwright

from discovery.check_browser import check
from quality.check_browser import main as verify

from .generate import plan, translate
from .inspect import FOLDER


def check_regions(planner=plan, folder=FOLDER):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1240, "height": 970})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:160]))
        page.set_content((folder / "scenes.html").read_text())
        page.wait_for_function(
            "document.querySelector('#number').textContent.startsWith('1 of 520')"
        )
        z = planner(*page.evaluate("language[+list.value].slice(2,4)"))
        assert z == page.evaluate("z")
        labels = z["groups"][1]["regions"]
        index = labels.index(Counter(labels).most_common(1)[0][0])
        page.select_option("#ni", index=index)
        assert page.evaluate("Number($('ni').value)") == index
        page.click("#region")
        page.screenshot(path=folder / "region.png")
        x = page.evaluate("part().x")
        page.fill("#num-x", str(x + 8))
        page.press("#num-x", "Tab")
        assert page.evaluate("z") == translate(z, 1, index, 8, 0)
        assert check(page) < 0.5
        page.click("#undo")
        assert page.evaluate("z") == z
        a, b = page.evaluate("""()=>{
             const rect=$('handles').getBoundingClientRect(), node=part();
             const [x,y]=point([0,0],group(),node,z.shared[node.type]||{});
             return [rect.x+x*rect.width/z.side,rect.y+y*rect.height/z.side];
        }""")
        page.mouse.move(a, b)
        page.mouse.down()
        page.mouse.move(a + 20, b - 14, steps=2)
        page.mouse.up()
        dx = page.evaluate("part().x") - x
        dy = page.evaluate("part().y") - z["groups"][1]["parts"][index]["y"]
        assert dx and dy
        edited = translate(z, 1, index, dx, dy)
        assert page.evaluate("z") == edited
        assert check(page) < 0.5
        export = page.evaluate(
            "async()=>await (await fetch($('download').href)).json()"
        )
        assert export == edited
        page.select_option("#gi", index=0)
        assert page.is_hidden("#region")
        page.set_input_files(
            "#upload",
            {
                "name": "edit.json",
                "mimeType": "application/json",
                "buffer": json.dumps(edited).encode(),
            },
        )
        page.wait_for_function("document.querySelector('#case').value==='imported'")
        assert page.evaluate("z") == edited
        page.select_option("#gi", index=1)
        assert page.is_visible("#region")
        assert not errors, errors
        print("Linked edit", dx, dy, "replayed", flush=True)
        browser.close()


if __name__ == "__main__":
    check_regions()
    verify(plan, FOLDER)
