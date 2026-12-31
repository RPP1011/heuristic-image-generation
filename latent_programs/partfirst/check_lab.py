"""Exercise the exported HTML offline in Chromium, including an actual drag."""
from pathlib import Path
import json
from shutil import which
import sys

from playwright.sync_api import sync_playwright


def check(html):
    with sync_playwright() as api:
        browser=api.chromium.launch(executable_path=which("chromium"))
        page=browser.new_page(viewport={"width":1280,"height":850})
        page.set_default_timeout(7000)
        errors=[]
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("request",lambda r:errors.append(r.url[:100]) if r.url.startswith("http") else None)
        page.context.set_offline(True)
        page.set_content(html.read_text())
        assert not errors,errors
        page.wait_for_function("document.querySelector('#word').value==='elephant'")
        assert page.locator("#word option").count()==64
        page.wait_for_function("document.querySelector('.options canvas').width===124")
        page.screenshot(path=html.parent/"lab.png",full_page=True)
        page.select_option("#word","crab")
        for button in page.locator("#options button").all():
            button.click()
            assert page.locator("#parts option").count()>=2
        page.click("[data-name=strokes]")
        page.select_option("#parts","part_1")
        page.focus("#art")
        page.keyboard.press("ArrowRight")
        with page.expect_download() as saved:
            page.click("#json")
        p=json.loads(saved.value.path().read_text())
        assert p["groups"]["part_1"]["shift"]==[1,0]
        page.click("#reset")
        box=page.locator("#art").bounding_box()
        x,y=page.eval_on_selector("#art","""c=>{
          const {data}=c.getContext('2d').getImageData(0,0,c.width,c.height);
          for(let i=0;i<data.length;i+=4) if(data[i]<50) return [(i/4%c.width+.5)/c.width,(Math.floor(i/4/c.width)+.5)/c.height];
        }""")
        pos=box["x"]+box["width"]*x, box["y"]+box["height"]*y
        page.mouse.move(*pos)
        page.mouse.down()
        page.mouse.move(pos[0]+25,pos[1]+12,steps=3)
        page.mouse.up()
        assert page.input_value("#parts").startswith("part_")
        with page.expect_download() as saved:
            page.click("#json")
        p=json.loads(saved.value.path().read_text())
        assert any(g.get("shift",[0])[0]>5 for g in p["groups"].values())
        with page.expect_download() as saved:
            page.click("#png")
        assert saved.value.path().read_bytes().startswith(b"\x89PNG")
        page.click("#photo")
        assert page.locator("#word option").count()==80
        page.select_option("#word","airplane")
        for button in page.locator("#options button").all():
            button.click()
            assert page.locator("#parts option").count()>1
        page.click("[data-name=full]")
        page.select_option("#parts","part_1")
        page.set_viewport_size({"width":385,"height":800})
        page.screenshot(path=html.parent/"mobile.png",full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("#next")
        assert page.input_value("#word")!="airplane"
        assert not errors,errors
        browser.close()
        print("Tested offline. All methods, drag, keyboard, JSON, PNG and mobile passed.")


if __name__=="__main__":
    check(Path(sys.argv[1]))
