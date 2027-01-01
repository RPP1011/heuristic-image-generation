"""Exercise one packaged local viewer and compare each ZIP member with the rendered input."""

import argparse
import json
from pathlib import Path
from shutil import which
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

from .measure import DATA, FRAMES


def check(folder):
    with ZipFile(folder / "scenes.zip") as archive:
        scores = json.loads(archive.read("scores.json"))
        frames = scores[0]["word"] == "frame"
        root = FRAMES if frames else DATA
        assert len(scores) == (2000 if frames else 2418)
        for r in scores:
            name = r["id"] + "-" + r["word"] + ".json"
            assert archive.read("scenes/" + name) == (root / name).read_bytes()
    with sync_playwright() as api:
        browser = api.chromium.launch(executable_path=which("chromium"))
        page = browser.new_page(viewport={"width": 1240, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.context.set_offline(True)
        page.set_content((folder / "inspector.html").read_text())
        page.locator("#app").wait_for(state="visible")
        print(page.inner_text("#info"))
        assert page.locator("#category option").count() == (1 if frames else 80)
        assert page.locator("#photo").evaluate("img=>img.naturalWidth") == 160
        scene = json.loads(page.input_value("#json"))

        def picture():
            return page.locator("#view").evaluate("c=>c.toDataURL()")

        before = picture()
        page.click("#base")
        assert picture() != before
        page.click("#reset")
        assert picture() == before
        scene["groups"]["subject"]["shift"] = [20, 0]
        page.fill("#json", json.dumps(scene))
        page.click("#render")
        assert picture() != before and not page.inner_text("#errors")
        with page.expect_download() as event:
            page.click("#save")
        assert json.loads(event.value.path().read_bytes()) == scene
        page.click("#next")
        assert picture() != before
        page.select_option("#rank", index=8)
        assert page.input_value("#item") == page.input_value("#rank")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        browser.close()
        print("All ZIP entries match. Offline edit and download passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        check(folder)
