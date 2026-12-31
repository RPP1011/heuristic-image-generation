"""Check all 456 image bytes and navigation in the offline evidence viewer."""

import base64
import hashlib
import json

from playwright.sync_api import sync_playwright

from layout.data import ROOT as LAYOUT

from .trace import CACHE


def run(browser):
    manifest = json.loads((LAYOUT / "manifest.json").read_text())
    page = browser.new_page(viewport={"width": 1280, "height": 940})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:120]))
    page.set_content((CACHE / "gallery.html").read_text())
    assert not errors, errors
    assert page.locator("article").count() == 4
    page.click("#two")
    assert page.locator("article").count() == 2 and page.locator(".bar").count() == 4
    assert page.locator("h2").first.text_content().startswith("toothbrush")
    page.screenshot(path=CACHE / "preview.png")
    page.click("#back")
    assert page.locator("#count").text_content() == "100 of 100"
    page.click("#next")
    assert page.locator("#count").text_content() == "1 of 100"
    page.select_option("#prompt", "1")
    assert (
        page.locator("figcaption").first.text_content().startswith("book above horse")
    )
    page.click("#one")
    page.select_option("#prompt", "63")
    assert page.locator("h2").first.text_content().startswith("zebra")
    page.set_viewport_size({"width": 375, "height": 842})
    for key in ["one", "two"]:
        page.click("#" + key)
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
    for m, n in enumerate([64, 100]):
        page.evaluate("m=>change(m)", m)
        for j in range(n):
            keys = page.evaluate(
                "j=>{show(j);return panels[(mode?64:0)+j].map((r,i)=>[r.key,document.images[i].src.split(',')[1]])}",
                j,
            )
            for k, s in keys:
                assert (
                    hashlib.sha256(base64.b64decode(s)).hexdigest()
                    == manifest[k]["sha256"]
                )
    assert not errors, errors
    print("Checked all 456 images across 164 pages")
    page.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        run(browser)
        browser.close()
