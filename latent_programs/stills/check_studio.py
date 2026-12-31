"""Optional offline interface smoke test with Playwright and Chromium."""

from pathlib import Path
from shutil import which

from playwright.sync_api import sync_playwright

root = Path("cache/stills")
CHECK = """() => {
 const result=[];
 for(const obj of data){
   $("models").value=obj.id;load();draw();
   const img=canvas.toDataURL(),v=ctx.getImageData(0,0,256,256).data;
   let shaded=0;for(let j=0;j<v.length;j+=4)if(Math.abs(v[j]-232)>6)shaded++;
   params.A=246;draw();const poseChanged=canvas.toDataURL()!==img;
   const posed=canvas.toDataURL(); params.paint=2;draw();
   const colorChanged=canvas.toDataURL()!==posed;
   const colored=canvas.toDataURL(), saved=program;
   params.yaw=-72;draw();const yawChanged=canvas.toDataURL()!==colored;
   restore(saved);draw();
   if(canvas.toDataURL()!==colored)throw Error("restore mismatch");
   result.push([obj.name,shaded,poseChanged,colorChanged,yawChanged]);
 }
 return result
}"""


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=which("chromium"))
        page = browser.new_page(viewport={"width": 1120, "height": 915})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_content((root / "studio.html").read_text())
        page.wait_for_timeout(250)
        print(errors, flush=True)
        page.screenshot(path=str(root / "preview.png"))
        results = page.evaluate(CHECK)
        print(results, flush=True)
        assert len(results) == 18 and all(r[1] > 50 and all(r[2:]) for r in results)
        page.select_option("#models", "foldchair_102255")
        page.click("#colors button:nth-of-type(2)")
        page.locator("summary").click()
        for field in ["save", "json"]:
            with page.expect_download() as d:
                page.click("#" + field)
            assert d.value.path().stat().st_size > 100
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.body.scrollWidth") == 390
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
