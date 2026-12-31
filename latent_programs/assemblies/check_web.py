import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from assemblies.generate import decode, plan

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path="/usr/bin/chromium", headless=True)
    p = b.new_page(viewport={"width": 1150, "height": 850})
    p.on("pageerror", lambda e: print(str(e)[:160]))
    p.set_content(Path("cache/assemblies/studio.html").read_text())
    p.screenshot(path="cache/assemblies/page.png")
    for w, seed, blend in (
        ("boat above water", 23, True),
        ("elephant", 23, False),
        ("bird left of car", 71, False),
        ("horse below road", 110, True),
        ("train", 1, True),
    ):
        p.locator("#prompt").fill(w)
        p.locator("#seed").fill(str(seed))
        p.locator("#blend").set_checked(blend)
        p.locator("#run").click()
        assert p.locator("#error").inner_text() == ""
        a = p.evaluate("state")
        z = plan(w, seed, aligned=True, blend=blend)
        rgb = np.array(
            Image.open(
                io.BytesIO(
                    base64.b64decode(
                        p.locator("#save").get_attribute("href").split(",")[1]
                    )
                )
            )
        )[:, :, :3]
        assert a == z
        mae = abs(decode(z).astype(float) - rgb).mean()
        assert mae < 0.01
        print(w, seed, blend, mae)
    p.locator("summary").last.click()
    p.locator("#paint").click()
    p.locator("#type").click()
    p.locator("#west").click()
    assert p.evaluate("state.groups[0].center[0]") == 21
    p.locator("#prompt").fill("no-such-term")
    p.locator("#run").click()
    assert "No exact" in p.locator("#error").inner_text()
    p.set_viewport_size({"width": 375, "height": 760})
    assert p.evaluate("document.documentElement.scrollWidth") <= 375
    p.set_content(Path("cache/assemblies/blind-review.html").read_text())
    p.evaluate('for(let i=0;i<64;i++)document.getElementById("action").click()')
    assert "0 correct out of 64" in p.locator("#title").inner_text()
    b.close()
