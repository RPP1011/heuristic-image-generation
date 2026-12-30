"""Check the offline browser implementation against the NumPy interpreter."""

import shutil
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from predict import ARMS, down, infer, library, visible


def check():
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=shutil.which("chromium"))
        p = b.new_page(viewport={"width": 1120, "height": 1150})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.set_content(Path("prediction.html").read_text())
        assert not errors, errors
        p.locator("#atlas").screenshot(path="prediction.png")
        if p.get_by_text("Largest gain").count():
            p.get_by_text("Largest gain").click()
            assert "14.02 RMSE" in p.locator("#frames").inner_text()
            p.locator("#trial").screenshot(path="cache/predict_win.png")
            p.get_by_text("Largest loss").click()
            assert "123.23 RMSE" in p.locator("#frames").inner_text()
            p.locator("#trial").screenshot(path="cache/predict_loss.png")
        levels = [library(k) for k in ARMS]
        for j, s in enumerate([8, 16, 32], 1):
            p.select_option("#size", str(s))
            data = (
                np.random.default_rng(318)
                .uniform(0, 255, size=s * s)
                .astype(np.float32)
            )
            for t in [0, 3, 4, 5, 6]:
                result = p.evaluate(
                    "([a,t])=>models.map(m=>predict(a,t,m))", [data.tolist(), t]
                )
                for m, r in zip(levels, result):
                    d = 2 if t == 5 else 4
                    k, _, out = (
                        infer(m[j], data[visible(s, t)], s, corner=t)
                        if t < 5
                        else infer(m[j], down(data[None], s, d), s, factor=d)
                    )
                    assert k == r["k"], (k, r["k"])
                    np.testing.assert_allclose(out.ravel(), r["out"], atol=0.002)
        p.select_option("#order", "even")
        p.select_option("#pick", "99")
        p.select_option("#task", "5")
        p.click("#next")
        p.select_option("#scope", "2")
        assert p.locator("#scores tr").count() == 8
        p.set_viewport_size({"width": 375, "height": 800})
        assert p.evaluate("document.documentElement.scrollWidth") <= 375
        assert not errors, errors
        print("All 60 prediction replays matched, mobile layout passed")
        b.close()


if __name__ == "__main__":
    check()
