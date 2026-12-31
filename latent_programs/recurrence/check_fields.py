"""Check all term switches and both controls in the local-only field inspector."""

from playwright.sync_api import sync_playwright

from .data import CACHE


def test(browser):
    page = browser.new_page(viewport={"width": 1160, "height": 1070})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:180]))
    page.set_content((CACHE / "fields.html").read_text(), timeout=120000)

    def wait():
        page.wait_for_function(
            "document.body.dataset.ready===photo.value+'-'+term.value"
        )

    wait()
    page.screenshot(path=CACHE / "fields.png", full_page=True)
    assert page.evaluate("all.length") == 2048
    assert page.locator("#term option").count() == 80
    assert (
        page.evaluate(
            "Object.values(data.queries).reduce((n,k)=>n+Object.keys(k).length,0)"
        )
        == 3432
    )
    assert page.evaluate(
        "Object.values(data.queries).every(q=>Object.values(q).every(([h,m])=>atob(h).length===3072 && atob(m).length===512))"
    )
    count = 0
    for i in range(80):
        page.select_option("#term", index=i)
        wait()
        count += page.locator("#photo option").count()
        assert page.locator("#renders img").count() == 4
    assert count == 3432
    page.select_option("#term", "bridge")
    wait()
    page.click("#next")
    wait()
    page.click("#back")
    wait()
    page.evaluate(
        "populate(all.find(k=>data.queries[k].bridge && Object.keys(data.queries[k]).length>1))"
    )
    wait()
    old = page.locator("#photo").input_value()
    page.locator("#others button[aria-pressed=false]").first.click()
    wait()
    assert old == page.locator("#photo").input_value()
    for key, field, options in [("signal", "field", 3), ("graph", "mask", 4)]:
        images = set()
        for i in range(options):
            page.select_option("#" + key, str(i))
            images.add(page.locator("#" + field).evaluate("el=>el.toDataURL()"))
        print(field, "distinct", len(images), flush=True)
        if key == "signal":
            assert len(images) == 3
    page.set_viewport_size({"width": 375, "height": 820})
    assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
    assert not errors, errors
    page.close()
    print(count, "mentions across all 80 terms", flush=True)


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        test(browser)
        browser.close()
