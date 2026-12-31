"""Check browser graph, occurrence tint and shared tint against Python."""

import json

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from branches.concept_graph import compile_input, replay_edit
from branches.editor import render
from branches.token_view import OUT


def main():
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            executable_path="/usr/bin/chromium", args=["--no-sandbox"]
        )
        page = b.new_page(viewport={"width": 1240, "height": 1110})
        errors = []
        page.on("pageerror", lambda e: errors.append(e))
        page.set_content(OUT.read_text())
        page.wait_for_function("document.getElementById('save').disabled===false")
        page.click("#reuse")
        page.screenshot(path=str(OUT.with_suffix(".png")), full_page=True)
        for shared in (False, True):
            page.set_checked("#shared", shared)
            with page.expect_download() as d:
                page.click("#save")
            dest = OUT.with_name("shared.json" if shared else "one.json")
            d.value.save_as(dest)
            state = json.loads(dest.read_text())
            graph = compile_input(dest)
            i = state["selection"]
            path = tuple(state["graph"]["paths"][i])
            assert (
                len(state["graph"]["occurrences"][str(state["graph"]["types"][i])]) >= 2
            )
            for j, roles in enumerate(state["graph"]["paths"]):
                assert graph.instances[tuple(roles)] == dict(
                    graph.instances[tuple(roles)],
                    node=j,
                    type=state["graph"]["types"][j],
                )
            selected = (
                {"path": path}
                if not shared
                else {"type_id": graph.instances[path]["type"]}
            )
            expected = render(
                graph.grid(**selected, delta=state["tint_rgb5"]), graph.book
            )
            np.testing.assert_array_equal(expected, replay_edit(graph, state))
            actual = np.array(
                page.evaluate("Array.from(ctx('edit').getImageData(0,0,128,128).data)"),
                np.uint8,
            ).reshape(128, 128, 4)
            np.testing.assert_array_equal(expected, actual[:, :, :3])
            print(shared, i, len(state["selected_cells"]))
        page.click("#next")
        assert page.evaluate("selected") != i
        assert not errors
        b.close()
        with Image.open(OUT.with_suffix(".png")) as img:
            img.thumbnail((720, 800))
            img.save(OUT.with_name("preview.png"))


if __name__ == "__main__":
    main()
