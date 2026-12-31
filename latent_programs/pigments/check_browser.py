"""Check offline material changes, meshes and exact state transfer in the actual editor."""

import argparse
import json
from copy import deepcopy

from playwright.sync_api import sync_playwright

from backdrops.check_browser import check

from .data import CACHE
from .generate import paint, plan, strip, swatches
from .studio import bent


def test(browser, path, indices, n):
    page = browser.new_page(viewport={"width": 1280, "height": 1110}, offline=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:190]))
    page.set_content(path.read_text())
    page.wait_for_function(
        "$('number').textContent.startsWith('1 of '+language.length)", timeout=12000
    )
    assert page.locator("#trial option").count() == n
    diffs = []
    for index in indices:
        if index:
            page.select_option("#trial", str(index))
            page.wait_for_function(
                f"$('number').textContent.startsWith('{index + 1} of {n}')"
            )
        text, s = page.evaluate("language[Number(list.value)].slice(2,4)")
        bare, pairs = strip(text)
        before = plan(text, s)
        original = plan(bare, s)
        diffs.append(check(page, before))
        if index == 0:
            page.screenshot(path=path.parent / "preview.png", full_page=True)
        for subject, (noun, m) in enumerate(pairs, 1):
            page.select_option("#gi", index=subject)
            assert page.locator("#palette button").count() == 12
            word = "blue" if m != "blue" else "red"
            for all_cells in (False, True):
                page.set_checked("#allCells", all_cells)
                page.click("#dye-" + word)
                new = deepcopy(before)
                new["groups"][subject] = deepcopy(original["groups"][subject])
                paint(
                    new["groups"][subject],
                    swatches()[noun][word]["rgb"],
                    whole=all_cells,
                )
                diffs.append(check(page, new))
                page.click("#undo")
                diffs.append(check(page, before))
            for key, value in zip("ABC", [20, 65, 15], strict=True):
                page.fill("#weight" + key, str(value))
            page.click("#applyBend")
            changed = bent(text, s, subject, [0.2, 0.65, 0.15])
            diffs.append(check(page, changed))
            page.click("#dye-original")
            restored = bent(bare, s, subject, [0.2, 0.65, 0.15])
            changed["groups"][subject] = restored["groups"][subject]
            diffs.append(check(page, changed))
            page.click("#undo")
            page.click("#undo")
            diffs.append(check(page, before))
        print(index, text, round(max(diffs), 5), flush=True)
    page.set_input_files(
        "#upload",
        {
            "name": "color.json",
            "mimeType": "application/json",
            "buffer": json.dumps(changed).encode(),
        },
    )
    page.wait_for_function("$('case').value==='imported'")
    assert page.locator("#paintLab").is_hidden() and page.locator("#bend").is_hidden()
    diffs.append(check(page, changed))
    page.set_viewport_size({"width": 385, "height": 815})
    page.select_option("#case", "current")
    page.select_option("#gi", index=1)
    assert page.evaluate("document.body.scrollWidth<=innerWidth")
    print("checks", len(diffs), max(diffs), flush=True)
    assert not errors, errors
    page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/chromium")
        if args.full:
            test(b, CACHE / "scenes.html", [0, 76, 128, 160, 559], 560)
        else:
            test(b, CACHE / "try/scenes.html", [0, 2], 4)
        b.close()


if __name__ == "__main__":
    main()
