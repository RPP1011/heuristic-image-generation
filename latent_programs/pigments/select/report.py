"""Compare the complete earlier and selective archives using the same denominators."""

import io
import json
from zipfile import ZipFile

from PIL import Image

from distinctive.data import ROOT as BEFORE
from pigments.data import ROOT as OLD
from pigments.report import key, label, measurements, sheet

from .generate import ROOT


def run():
    suite = json.loads((OLD / "suite.json").read_bytes())
    rows = json.loads((ROOT / "manifest.json").read_bytes())
    with ZipFile(ROOT / "images.zip") as arc:
        images = {
            k: Image.open(io.BytesIO(arc.read(k + ".png"))).convert("RGB")
            for k in suite
        }
    out = measurements(rows, images)
    (ROOT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    page, pen = sheet(
        840,
        80 + 300 * 6,
        "How much of a surface changes?",
        "Original, default and selective   /   First requests for two original words, two lessons and two pairs",
    )
    with ZipFile(BEFORE / "images.zip") as source, ZipFile(OLD / "images.zip") as orig:
        for j, i in enumerate([0, 2, 128, 130, 160, 164]):
            k = key(i)
            name, _, base = suite[k]
            target = Image.open(io.BytesIO(source.read(base + ".png")))
            earlier = Image.open(io.BytesIO(orig.read(k + ".png")))
            y = 80 + 300 * j
            label(pen, 24, y, name, 14, True)
            label(pen, 292, y, "Default", 14, True)
            label(pen, 560, y, "Selective", 14, True)
            for n, im in enumerate([target, earlier, images[k]]):
                page.paste(im, (24 + 268 * n, y + 25))
    page.save(ROOT / "native.png")
    for g, info in out.items():
        print(g, info["intervals"]["fraction_cells"], info["unchanged"])


if __name__ == "__main__":
    run()
