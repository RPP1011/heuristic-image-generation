"""Run with Python Playwright and Chromium. No public server or network required."""

import argparse
import json
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import which
from threading import Thread

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1] / "docs"


class Project(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.server.standalone and self.path == "/heuristic-image-generation/":
            body = self.server.standalone.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.server.standalone or not self.path.startswith("/heuristic-image-generation/"):
            return self.send_error(404)
        self.path = self.path.removeprefix("/heuristic-image-generation")
        return super().do_GET()

    def log_message(self, *_):
        pass


def gallery(page, directory):
    """Exercise the actual thumbnails, style controls and PNG download path."""
    directory.mkdir(parents=True, exist_ok=True)
    page.select_option("#size","512")
    for i, name in enumerate(("coast","alpine","reef","space","city","table","desert")):
        for style in ("auto","ink","paper","neon"):
            start = time.monotonic()
            if style=="auto":
                page.eval_on_selector("#style","s => s.value='auto'")
                page.locator("#examples button").nth(i).click()
            else:
                page.select_option("#style",style)
            page.locator("#inspect:enabled").wait_for()
            assert page.locator("#error").is_hidden(), page.inner_text("#error")
            assert page.locator("#notes").is_hidden(), page.inner_text("#notes")
            elapsed = time.monotonic()-start
            with page.expect_download() as download:
                page.click("#save")
            key = name+"-"+style
            download.value.save_as(directory/(key+".png"))
            # Read both editor views before layout of a potentially large textarea.
            scene, plan = page.evaluate("""() => {
                const byId = id => document.getElementById(id);
                byId('inspect').click();
                const text = byId('json').value;
                byId('source').value = 'plan';
                byId('source').dispatchEvent(new Event('change'));
                const plan = JSON.parse(byId('json').value);
                byId('editor').close();
                return [text,plan];
            }""")
            (directory/(key+".json")).write_text(scene)
            assert plan["resolved"].get("kind","coast")==name
            assert plan["resolved"].get("style","auto")==style
            (directory/(key+".plan.json")).write_text(json.dumps(plan,indent=2))
            if style=="auto":
                groups=json.loads(scene)["groups"]
            else:
                assert groups==json.loads(scene)["groups"]
            print(f"{key} {elapsed:.3f}s {len(scene)} bytes",flush=True)


def check(url, capture, standalone, samples):
    with sync_playwright() as api:
        browser = api.chromium.launch(executable_path=which("chromium"))
        page = browser.new_page(viewport={"width": 1360, "height": 880})
        errors, external = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: external.append(request.url[:100]) if not
                request.url.startswith(("data:", "file:", "http://127.0.0.1:")) else None)
        page.on("console", lambda m: print(m.text[:200]) if m.type == "error" else None)
        page.goto(url)
        if standalone:
            page.context.set_offline(True)
        page.wait_for_function("!document.querySelector('#save').disabled || !document.querySelector('#error').hidden")
        assert not errors, errors
        assert page.locator("#error").is_hidden(), page.inner_text("#error")
        if capture:
            capture.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=capture/"desktop.png",full_page=True)
        with page.expect_download() as download:
            page.click("#save")
        assert download.value.suggested_filename.endswith("-2-1024.png")
        if capture:
            download.value.save_as(capture/"lumen.png")
        page.click("#trace")
        assert '"landmark_color": "red"' in page.inner_text("#mappingJson")
        page.get_by_role("button",name="Sailboats",exact=True).click()
        view = json.loads(page.inner_text("#mappingJson"))
        assert view["explicit"]["boats_side"]=="left"
        assert "boat_1" in view["groups"] and view["surfaces"]
        if capture:
            page.screenshot(path=capture/"mapping.png")
        page.click("#openScene")
        assert "boat_1" in page.input_value("#json")
        page.keyboard.press("Escape")
        page.set_viewport_size({"width":390, "height":844})
        if capture:
            page.screenshot(path=capture/"mobile.png",full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.select_option("#size","256")
        page.check("#codec")
        page.get_by_text("Starling Bay",exact=True).click()
        page.wait_for_function("document.querySelector('#caption').textContent.includes('Codec')")
        assert page.eval_on_selector("#image","c=>c.width===256")
        page.click("#inspect")
        page.select_option("#source","tokens")
        assert page.eval_on_selector("#json","t=>JSON.parse(t.value).tokens.length===64")
        page.select_option("#source","scene")
        assert '"STARLING BAY"' in page.input_value("#json")
        page.fill("#json","bad")
        page.click("#apply")
        page.locator("#editError").wait_for(state="visible")
        page.select_option("#source","plan")
        assert "moonlit" in page.input_value("#json")
        page.keyboard.press("Escape")
        page.uncheck("#codec")
        page.fill("#prompt","A cottage on the left and a boat on the left")
        page.click("#make")
        page.locator("#error").wait_for(state="visible")
        page.fill("#prompt","A sunny poster titled 'Norway' with a cottage and two gulls")
        page.click("#make")
        page.locator("#inspect:enabled").wait_for()
        page.click("#inspect")
        text = page.input_value("#json")
        assert "NORWAY" in text
        page.eval_on_selector("#json", """t => {
            t.focus();
            const i = t.value.indexOf('NORWAY');
            t.setSelectionRange(i, i+6);
        }""")
        page.keyboard.insert_text("SWEDEN")
        assert "SWEDEN" in page.input_value("#json")
        page.click("#apply")
        page.locator("#editor").wait_for(state="hidden")
        assert "Edited" in page.inner_text("#caption")
        page.click("#inspect")
        assert "SWEDEN" in page.input_value("#json")
        page.keyboard.press("Escape")
        page.click("#trace")
        page.get_by_role("button",name="Title",exact=True).click()
        view = json.loads(page.inner_text("#mappingJson"))
        assert view["explicit"]["title"]=="Norway"
        assert view["surfaces"]["heading_title"]["text"]["value"]=="SWEDEN"
        assert page.eval_on_selector("#mapping","e=>e.scrollWidth<=e.clientWidth")
        page.keyboard.press("Escape")
        page.click("#prompts")
        page.get_by_role("button",name="A red bicycle",exact=True).wait_for()
        page.locator("#candidates button").first.wait_for()
        if capture:
            page.set_viewport_size({"width":1360,"height":880})
            page.screenshot(path=capture/"lab.png",full_page=True)
        page.fill("#idea","Two zebras")
        page.click("#make")
        assert "Two zebras" in page.inner_text("#completion")
        page.click("#candidates button:last-child")
        assert page.locator("#candidates button:last-child").get_attribute("aria-pressed")=="true"
        with page.expect_download() as download:
            page.click("#save")
        assert "Two zebras" in download.value.path().read_text()
        page.get_by_role("button", name="Two cats and a sofa").click()
        assert "Two cats on a sofa" in page.inner_text("#completion")
        page.click("#posters")
        assert "Edited" in page.inner_text("#caption")
        assert not errors, errors
        page.set_viewport_size({"width":1360,"height":880})
        page.get_by_text("Orbit",exact=True).click()
        page.locator("#inspect:enabled").wait_for()
        for style in ("ink","paper","neon","auto"):
            page.select_option("#style",style)
            page.locator("#inspect:enabled").wait_for()
            assert page.locator("#error").is_hidden(), page.inner_text("#error")
            assert page.locator("#notes").is_hidden(), page.inner_text("#notes")
        page.fill("#prompt","A striped teal vase and two striped red mugs")
        page.click("#make")
        page.locator("#inspect:enabled").wait_for()
        page.click("#trace")
        page.get_by_role("button",name="Coffee",exact=True).click()
        view = json.loads(page.inner_text("#mappingJson"))
        assert view["explicit"]["mug_striped"]
        assert view["patterns"]["ivory"]["type"]=="stripes"
        assert view["surfaces"]["mug_1_enamel"]["pattern"]["use"]=="ivory"
        page.click("#openScene")
        scene = json.loads(page.input_value("#json"))
        scene["patterns"]["ivory"]["duty"] = 0.18
        page.fill("#json",json.dumps(scene))
        page.click("#apply")
        page.locator("#editor").wait_for(state="hidden")
        page.click("#trace")
        page.get_by_role("button",name="Vase",exact=True).click()
        assert json.loads(page.inner_text("#mappingJson"))["patterns"]["ivory"]["duty"]==0.18
        page.keyboard.press("Escape")

        page.select_option("#size","256")
        page.fill("#prompt","Two red pandas on a tree branch")
        page.click("#make")
        page.locator("#inspect:enabled").wait_for()
        assert page.locator("#error").is_hidden(),page.inner_text("#error")
        page.click("#inspect")
        page.select_option("#source","latent")
        latent=json.loads(page.input_value("#json"))
        assert [r["concept"] for r in latent["instances"]]==["branch","red_panda","red_panda"]
        latent["instances"][1]["joints"]={"right_head":{"turn_deg":12}}
        page.fill("#json",json.dumps(latent))
        page.click("#apply")
        page.locator("#editor").wait_for(state="hidden")
        page.click("#trace")
        page.get_by_role("button",name="red panda 2",exact=True).click()
        groups=json.loads(page.inner_text("#mappingJson"))["groups"]
        assert groups["red_panda_2.right_head"]["turn_deg"]==12
        page.keyboard.press("Escape")

        page.fill("#prompt","Subjects: an office")
        page.click("#make")
        page.locator("#inspect:enabled").wait_for()
        assert page.locator("#error").is_hidden(),page.inner_text("#error")
        page.click("#inspect")
        page.select_option("#source","latent")
        latent=json.loads(page.input_value("#json"))
        assert latent["environment"]["regions"] and len(latent["instances"])>=2
        latent["instances"]=[]
        latent["environment"]["regions"].append({"box":[34,80,95,115],"rim":[2,21,30,44],"base":[60,120,210]})
        page.fill("#json",json.dumps(latent))
        page.click("#apply")
        page.locator("#editor").wait_for(state="hidden")
        assert page.locator("#error").is_hidden(),page.inner_text("#error")

        page.click("#inspect")
        page.select_option("#source","latent")
        named={"vocabulary":latent["vocabulary"],"instances":[],"structure":{
            "panels":[{"position":[72,96],"size":[64,36],"role":"tv_screen"}],"split":152}}
        page.fill("#json",json.dumps(named))
        page.click("#apply")
        page.locator("#editor").wait_for(state="hidden")
        page.click("#trace")
        page.get_by_role("button",name="television screen (panel_1)",exact=True).click()
        detail=json.loads(page.inner_text("#mappingJson"))
        assert detail["explicit"]["source"]=="assigned"
        assert set(detail["surfaces"])=={"environment.1","environment.1.rim"}
        page.keyboard.press("Escape")

        if samples:
            gallery(page,samples)
        assert not errors, errors
        assert not external, external
        browser.close()
    print("Browser checks passed. No third-party requests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--standalone", type=Path)
    parser.add_argument("--gallery", type=Path)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",0),partial(Project,directory=str(ROOT))) as server:
        server.standalone = args.standalone
        Thread(target=server.serve_forever,daemon=True).start()
        check(f"http://127.0.0.1:{server.server_port}/heuristic-image-generation/",args.capture,args.standalone,args.gallery)
        server.shutdown()
