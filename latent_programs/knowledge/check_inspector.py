"""Optional browser check on the generated artifact, without a server."""

from playwright.sync_api import sync_playwright

from .fetch import ROOT
from .inspect_words import build


def main():
    build()
    with sync_playwright() as api:
        browser = api.chromium.launch(
            executable_path="/usr/bin/chromium", headless=True
        )
        for width in (1280, 390):
            errors = []
            page = browser.new_page(
                viewport={"width": width, "height": 940}, offline=True
            )
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.set_content((ROOT / "knowledge.html").read_text())
            assert page.locator("#heat div").count() == 16
            assert page.locator("#terms option").count() == 2260
            assert page.locator("#loss tr").count() >= 1
            page.screenshot(path=str(ROOT / f"inspector-{width}.png"), full_page=True)
            page.fill("#word", "train")
            assert page.locator("#title").inner_text() == "train"
            assert page.locator("#category").input_value() == "train"
            page.select_option("#corpus", "open")
            page.click("#next")
            page.click("#back")
            assert page.locator("#title").inner_text() == "train"
            page.fill("#word", "zz-unknown")
            assert "No exact match" in page.inner_text("#status")
            page.click("#example")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors, errors
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
