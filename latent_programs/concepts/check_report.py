"""Optional offline Chromium smoke test of the generated standalone report."""

from playwright.sync_api import sync_playwright

from .inspect import build


def main():
    document = build().read_text()
    with sync_playwright() as api:
        browser = api.chromium.launch(
            executable_path="/usr/bin/chromium", headless=True
        )
        for width in (390, 1280):
            page = browser.new_page(
                offline=True, viewport={"width": width, "height": 900}
            )
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.set_content(document)
            assert page.locator("#category option").count() == 81
            assert page.locator("#curve .bar").count() == 6
            assert page.locator("#traceTable .feature").count() == 9
            page.fill("#term", "car")
            page.select_option("#outcome", "incorrect")
            assert "35.7%" in page.inner_text("#decision")
            page.click("#all")
            page.wait_for_function(
                "document.getElementById('positive').naturalWidth==128"
            )
            page.screenshot(path=f"cache/concepts/report-{width}.png", full_page=True)
            for value in ["video", "external", "validation"]:
                page.select_option("#domain", value)
                assert page.locator("#choices option").count() > 50
                page.click("#sample")
                assert page.inner_text("#heading") == page.input_value("#term")
                page.fill("#term", "zzz-no-word")
                assert "No eligible" in page.inner_text("#status")
                page.click("#all")
                page.select_option("#category", index=1)
                assert "image questions" in page.inner_text("#categoryN")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not errors, errors
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
