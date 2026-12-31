"""Exercise the released editable programs entirely offline."""

from playwright.sync_api import sync_playwright

from affinity.check_browser import check_regions
from discovery.check_browser import check
from quality.check_browser import main

from . import aligned, direct, generate
from .inspect import FOLDER


def verify(aligned=aligned, generate=generate, direct=direct, folder=FOLDER):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1190, "height": 950})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:120]))
        page.set_content((folder / "scenes.html").read_text())
        page.wait_for_function(
            "document.querySelector('#number').textContent.startsWith('1 of 520')"
        )
        for index in [0, 257, 322, 519]:
            page.select_option("#trial", str(index))
            page.wait_for_function(
                f"document.querySelector('#number').textContent.startsWith('{index + 1} of 520')"
            )
            args = page.evaluate("language[+list.value].slice(2,4)")
            page.check("#direct")
            assert page.evaluate("z") == direct.plan(*args)
            err = check(page)
            print("RGB8", *args, err, flush=True)
            assert err < 0.5
            page.check("#surface")
            assert check(page) < 0.5
            page.check("#correction")
            assert not page.is_checked("#direct")
            page.click("#undo")
            assert page.is_checked("#direct")
            for name, model in [("global", generate), ("local", aligned)]:
                page.evaluate("window.previous=cases.current")
                page.select_option("#align", name)
                page.wait_for_function("cases.current!==window.previous")
                assert page.evaluate("z") == model.plan(*args)
                assert check(page) < 0.5
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    verify()
    check_regions(aligned.plan, FOLDER)
    main(aligned.plan, FOLDER)
