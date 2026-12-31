"""Offline smoke test with no gallery or prompt key."""

import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from . import guided, mean
from .check_browser import check
from .studio import render


def main():
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/chromium")
        errors = []
        for prompts in [
            ["a bridge"],
            ["boat above cat", "boat below cat", "umbrella", "bridge"],
        ]:
            path = render(prompts, 23, Path(tmp))
            page = browser.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)[:120]))
            page.set_content(path.read_text())
            assert not errors, errors
            page.wait_for_function("$('number').textContent.startsWith('1 of ')")
            assert page.is_visible("#next") == (len(prompts) > 1)
            assert "520 frozen" not in page.locator("body").inner_text()
            for i, prompt in enumerate(prompts, 1):
                if i > 1:
                    page.click("#next")
                    page.wait_for_function(
                        f"$('number').textContent.startsWith('{i} of ')"
                    )
                assert "Custom prompt" in page.locator("#number").inner_text()
                check(page, guided.plan(prompt, 23))
                page.click("#mean")
                check(page, mean.plan(prompt, 23))
                print(prompt, "matched")
            page.close()
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
