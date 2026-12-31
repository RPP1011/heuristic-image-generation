"""Exercise the fully embedded, offline landmark viewer in Chromium."""

from playwright.sync_api import sync_playwright

from .data import CACHE


def check(page):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_content((CACHE / "matches.html").read_text(), timeout=60000)
    page.locator("#app").wait_for(state="visible", timeout=60000)
    assert page.locator("#cat option").count() == 19
    assert page.locator("#method option").count() == 6
    assert page.locator("#num").get_attribute("max") == "12234"
    assert page.locator("#status").inner_text()
    page.screenshot(path=CACHE / "inspect.png", full_page=True)
    page.click("#prev")
    page.wait_for_function("document.querySelector('#num').value==='12234'")
    page.select_option("#cat", index=1)
    page.wait_for_function("document.querySelector('#num').value==='1'")
    first = page.locator("#key").inner_text()
    page.click("#next")
    page.wait_for_function("document.querySelector('#num').value==='2'")
    assert page.locator("#key").inner_text() != first
    for k in range(6):
        page.select_option("#method", index=k)
        page.click("#forward")
    page.click("#show")
    assert not page.locator("#show").is_checked()
    page.set_viewport_size({"width": 375, "height": 800})
    page.click("#src", position={"x": 54, "y": 110})
    assert page.evaluate("document.documentElement.scrollWidth<=375")
    assert not errors, errors
    print(page.locator("#status").inner_text(), page.locator("#point").inner_text())


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        check(browser.new_page(viewport={"width": 1050, "height": 850}, offline=True))
        browser.close()
