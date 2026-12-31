"""Keep paired outputs, full-frame differences, and examples at native size."""

import io
import json
import zipfile
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from affinity.generate import ROOT as OLD
from discovery.hidden import interval
from discovery.review import tasks
from quality.report import LABELS, collect, galleries

from .generate import ROOT as PRIOR
from .generate import plan as plain
from .light import ROOT, parameters, plan


def compare():
    suite = tasks()
    groups = defaultdict(lambda: defaultdict(list))
    records = {}
    sheet = Image.new("RGB", (1096, 6 * 295 + 104), "#f4f2ec")
    draw = ImageDraw.Draw(sheet)

    def text(x, y, msg, size):
        draw.text((x, y), msg, fill="#123933", font=ImageFont.load_default(size=size))

    text(18, 12, "Surface lighting   /   First six full images in frozen order", 24)
    for j, label in enumerate(
        [
            "Previous generator",
            "Gesture ranking",
            "With surface light",
            "Absolute change, 5x",
        ]
    ):
        text(18 + 266 * j, 52, label, 17)
    with (
        zipfile.ZipFile(OLD / "images.zip") as old,
        zipfile.ZipFile(PRIOR / "images.zip") as a,
        zipfile.ZipFile(ROOT / "images.zip") as b,
    ):
        for idx, (key, (kind, terms, seed)) in enumerate(suite.items()):
            prompt = " ".join(terms)
            z = plan(prompt, seed)
            assert z.pop("surface") == list(parameters()) and z == plain(prompt, seed)
            ia, ib = [
                np.array(Image.open(io.BytesIO(arc.read(key + ".png"))))
                for arc in [a, b]
            ]
            err = ib.astype(float) - ia
            v = [
                float((err != 0).any(2).mean()),
                float(abs(err).mean()),
                float(err.mean()),
            ]
            records[key] = v
            groups[kind][seed if kind == "pair" else terms[0]].append(v)
            if idx >= 6:
                continue
            text(18, 85 + 295 * idx, f"{key}    /    {prompt}    /    {seed}", 16)
            pics = [
                Image.open(io.BytesIO(old.read(key + ".png"))),
                Image.fromarray(ia),
                Image.fromarray(ib),
                Image.fromarray((abs(err) * 5).clip(0, 255).astype("uint8")),
            ]
            for j, im in enumerate(pics):
                sheet.paste(im, (18 + 266 * j, 110 + idx * 295))
    sheet.save(ROOT / "native.png")
    values = {
        k: interval(np.stack([np.mean(v, 0) for v in unit.values()]))
        for k, unit in groups.items()
    }
    print(values)
    return {
        "columns": ["fraction_changed", "absolute_rgb", "signed_rgb"],
        "groups": values,
        "per_image": records,
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    report = {"difference": compare(), "fields": LABELS, "groups": collect(ROOT, PRIOR)}
    (ROOT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    galleries(ROOT, PRIOR)
