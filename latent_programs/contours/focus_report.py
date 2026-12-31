"""Intervene downstream of the noun models. Verify geometry and measure contrast."""

import io
import json
import zipfile
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from discovery.geometry import matrix
from discovery.hidden import interval
from discovery.review import tasks
from quality.report import LABELS, collect, galleries

from .focus import BASE, ROOT, plan, sharp


def regions(subjects):
    mask = np.zeros((256, 256), "uint8")
    for group in subjects:
        cells = np.zeros_like(mask)
        for p in group["parts"]:
            if p["opacity"] >= 16:
                x, y = p["x"] + 126, p["y"] + 126
                cells[y : y + 4, x : x + 4] = 1
        m = matrix(group)[:2]
        m[:, 2] -= m[:, :2] @ np.float32([127.5, 127.5]) + 0.5
        mask |= cv2.warpAffine(cells, m, (256, 256), flags=cv2.INTER_NEAREST)
    kernel = np.ones((15, 15), "uint8")
    return cv2.erode(mask, kernel) > 0, cv2.dilate(mask, kernel) == 0


def energy(archive, key, areas):
    rgb = np.asarray(Image.open(io.BytesIO(archive.read(key + ".png"))))
    gray = cv2.cvtColor(rgb.astype("f"), cv2.COLOR_RGB2GRAY)
    power = np.square(gray - cv2.GaussianBlur(gray, (0, 0), 2))
    return [float(np.sqrt(power[m].mean())) if m.any() else None for m in areas]


def contrast():
    rows = {}
    groups = defaultdict(lambda: defaultdict(list))
    with (
        zipfile.ZipFile(BASE / "images.zip") as original,
        zipfile.ZipFile(ROOT / "images.zip") as new,
    ):
        for key, (kind, terms, seed) in tasks().items():
            prompt = " ".join(terms)
            a, b = sharp(prompt, seed), plan(prompt, seed)
            assert a["groups"][1:] == b["groups"][1:]
            areas = regions(a["groups"][1:])
            vals = [energy(arc, key, areas) for arc in (original, new)]
            rows[key] = vals
            groups[kind][seed if kind == "pair" else terms[0]].append(vals)
    (ROOT / "contrast.json").write_text(json.dumps(rows, indent=1) + "\n")
    stats = {
        "empty_interiors": sum(r[0][0] is None for r in rows.values()),
        "fields": ["subject", "outside"],
    }
    for kind, units in groups.items():
        x = np.stack([np.nanmean(np.asarray(v, float), axis=0) for v in units.values()])
        assert np.isfinite(x).all()
        stats[kind] = {
            "old": interval(x[:, 0]),
            "new": interval(x[:, 1]),
            "difference": interval(x[:, 1] - x[:, 0]),
        }
    return stats


if __name__ == "__main__":
    cv2.setNumThreads(1)
    report = {
        "fields": LABELS,
        "groups": collect(ROOT, BASE),
        "region_contrast": contrast(),
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    galleries(ROOT, BASE)
