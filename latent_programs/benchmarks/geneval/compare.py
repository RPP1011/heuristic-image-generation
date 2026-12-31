"""Display all four frozen samples for every single-object overlap with the gallery."""

import base64
import json
import shutil
from io import BytesIO

from generate import DEFAULT, ROOT, metadata
from PIL import Image
from playwright.sync_api import sync_playwright

from objects import render, streams


def card(source):
    return f'<img alt="128px render" src="data:image/png;base64,{base64.b64encode(source).decode()}">'


def compare():
    cases = {"bird": "Toucan", "boat": "Sailboat", "bus": "Bus", "truck": "Truck"}
    programs = streams()
    rows = ""
    for i, raw in enumerate(metadata(DEFAULT)):
        item = json.loads(raw)
        if item["tag"] != "single_object":
            continue
        label = item["include"][0]["class"]
        if label not in cases:
            continue
        data = BytesIO()
        Image.fromarray(render(programs[cases[label]])).save(data, format="PNG")
        rows += "<div>" + item["prompt"] + "</div>" + card(data.getvalue())
        for k in range(4):
            rows += card((DEFAULT / f"images/{i:05}/samples/{k:04}.png").read_bytes())
    if rows.count("<img") != 20:
        raise ValueError("incomplete comparison")
    html = (
        """<!doctype html><style>
    body{margin:0;font:16px system-ui;color:#142935;background:#f5f3ed}
    main{padding:30px;width:1000px;box-sizing:border-box}h1{font-size:27px;margin:0}
    section{display:grid;grid-template-columns:160px repeat(5,144px);gap:12px;align-items:center}
    img{width:144px;image-rendering:pixelated;border-radius:5px}b{color:#246556;font-size:14px}
    </style><main><h1>Hand programming versus automatic generation</h1>
    <p>Only the four automatic samples enter GenEval. The gallery supplies a hand-written layout for comparison.</p>
    <section><b>Prompt</b><b>Hand-written</b><b>Seed 42</b><b>Seed 43</b><b>Seed 44</b><b>Seed 45</b>"""
        + rows
        + "</section></main>"
    )
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=shutil.which("chromium"))
        p = b.new_page()
        p.set_content(html)
        p.locator("main").screenshot(
            path=str(ROOT / "benchmarks/geneval/baseline/comparison.png")
        )
        b.close()


if __name__ == "__main__":
    compare()
