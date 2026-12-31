"""Check local unselected programs in Chromium without using a server."""

from pathlib import Path

from playwright.sync_api import sync_playwright

from discovery.check_browser import check

from .generate import plan


def main(planner=plan, folder=Path("cache/quality"), alternate=None):
    with sync_playwright() as p:
        driver = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = driver.new_page(viewport={"width": 1180, "height": 930})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:120]))
        page.set_content((folder / "scenes.html").read_text())
        page.wait_for_function(
            "document.querySelector('#number').textContent.startsWith('1 of 520')"
        )
        page.screenshot(path=folder / "preview.png")
        for index in [0, 257, 322, 519]:
            page.select_option("#trial", str(index))
            page.wait_for_function(
                f"document.querySelector('#number').textContent.startsWith('{index + 1} of 520')"
            )
            name, seed = page.evaluate("language[+list.value].slice(2,4)")
            assert page.evaluate("z") == planner(name, seed)
            d = check(page)
            print(index, name, d, flush=True)
            assert d < 0.5
            page.check("#correction")
            assert page.evaluate("z") == planner(name, seed, corrected=True)
            assert check(page) < 0.5
            page.click("#undo")
            assert not page.is_checked("#correction")
            if alternate is not None:
                page.click("#soft")
                assert page.evaluate("z") == alternate(name, seed)
                assert check(page) < 0.5
                page.click("#sharp")
                assert page.evaluate("z") == planner(name, seed)
                page.click("#undo")
                assert page.evaluate("z") == alternate(name, seed)
                page.click("#undo")
                assert page.evaluate("z") == planner(name, seed)
        page.click("#next")
        page.wait_for_function(
            "document.querySelector('#number').textContent.startsWith('1 of 520')"
        )
        orig = page.evaluate("group().x")
        page.fill("#num-x", str(orig - 14))
        page.press("#num-x", "Tab")
        assert page.evaluate("group().x") == orig - 14
        assert page.evaluate("z.groups[0].x") == 128
        assert check(page) < 0.5
        page.click("#undo")
        assert page.evaluate("group().x") == orig
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        assert not errors, errors
        driver.close()


if __name__ == "__main__":
    main()
