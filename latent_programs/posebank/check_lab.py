"""Exercise the self-contained app with the network disabled."""

import hashlib
import json
import sys
from pathlib import Path
from shutil import which

from playwright.sync_api import sync_playwright

from .pack import OUT


def check(html):
    with sync_playwright() as api:
        browser = api.chromium.launch(executable_path=which("chromium"))
        page = browser.new_page(viewport={"width": 1220, "height": 880})
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: errors.append(r.url[:120]) if r.url.startswith("http") else None,
        )
        page.context.set_offline(True)
        page.set_content(html.read_text())
        assert not errors, errors
        page.wait_for_function("document.querySelector('#art').width === 512")
        assert page.locator("#subject option").count() == 64
        assert page.locator("#shots canvas").count() == 5
        page.screenshot(path=html.parent / "desktop.png", full_page=True)
        first = page.eval_on_selector("#art", "canvas=>canvas.toDataURL()")
        page.locator("#shots button").nth(0).click()
        page.wait_for_function(
            "v=>document.getElementById('art').toDataURL()!==v", arg=first
        )
        page.select_option("#subject", "fish")
        assert "cuts" in page.text_content("#info")
        page.locator("#shots button").nth(3).click()
        page.focus("#a")
        page.keyboard.press("ArrowRight")
        assert page.input_value("#a") == "-119"
        page.click("summary")
        page.select_option("#parts", "2")
        assert json.loads(page.text_content("#data"))["pose"] == [10, -119, -72]

        def saved(button):
            with page.expect_download() as result:
                page.click("#" + button)
            return result.value.path().read_bytes()

        z = saved("save")
        assert z == bytes([10, 137, 184])
        assert (
            hashlib.sha256(saved("bank")).hexdigest()
            == json.loads((OUT / "extended-storage.json").read_bytes())["sha256"]
        )
        page.click("#next")
        assert page.input_value("#subject") != "fish"
        page.set_input_files(
            "#file",
            {"name": "test.pose", "mimeType": "application/octet-stream", "buffer": z},
        )
        page.wait_for_function("document.getElementById('subject').value==='fish'")
        assert page.input_value("#b") == "-72"
        assert saved("png").startswith(b"\x89PNG")
        scene = json.loads(saved("scene"))
        assert "part_5" in scene["groups"] and "subject" in scene["groups"]
        page.set_viewport_size({"width": 385, "height": 840})
        page.screenshot(path=html.parent / "mobile.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        browser.close()
        print(
            "Network disabled. Sliders, five presets, path inspector, bank, code roundtrip, PNG, scene and mobile passed."
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
