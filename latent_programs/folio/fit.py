"""Estimate local shading and a bounded set of closed contrast contours."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tabby.fit import dump, fit
from tabby.program import N, S, render, signal, visibility

OUT = Path("run/folio")
SOURCES = json.loads(Path("folio/sources.json").read_text())


def reference(name, size=N):
    d = SOURCES[name]
    path = Path("cache/quality") / (str(d["image"]) + ".jpg")
    if hashlib.sha256(path.read_bytes()).hexdigest() != d["sha256"]:
        raise ValueError("Source digest mismatch")
    return np.array(
        Image.open(path)
        .convert("RGB")
        .crop(d["crop"])
        .resize((size, size), Image.Resampling.LANCZOS)
    )


def local_shapes(p, targets, ref, attachments):
    # Find connected differences from the initial smooth model of a material.
    owners = visibility(p)
    base = cv2.resize(signal(p, texture=False), (N, N), interpolation=cv2.INTER_LINEAR)
    err = cv2.GaussianBlur(ref.astype("f") - base, (5, 5), 1.05)
    luma = err @ np.array([0.3, 0.56, 0.14], dtype="f")
    chroma = err.max(2) - err.min(2)
    regions = p["surfaces"]
    for i, (name, o) in enumerate(list(regions.items()), 1):
        if name not in targets:
            continue
        limit, cut = targets[name]
        allowed = owners == i
        candidates = []
        for label, condition in [
            ("light", luma > cut),
            ("dark", luma < -cut),
            ("color", (chroma > cut * 1.7) & (abs(luma) <= cut)),
        ]:
            mask = (condition & allowed).astype("u1")
            for points in cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]:
                area = cv2.contourArea(points) / S**2
                if area < 1.7:
                    continue
                path = cv2.approxPolyDP(
                    points, S * (0.65 if area > 40 else 0.38), True
                )[:, 0, :]
                if len(path) < 3 or len(path) > 78:
                    continue
                x, y, w, h = cv2.boundingRect(points)
                interior = np.zeros((h, w), "u1")
                cv2.fillPoly(interior, [path - [x, y]], 1)
                take = interior.astype(bool)
                if mask[y : y + h, x : x + w][take].mean() < 0.82:
                    continue
                strength = np.abs(err[y : y + h, x : x + w][take]).mean()
                candidates.append(
                    (
                        np.sqrt(area) * strength,
                        label,
                        area,
                        ((path + 0.5) / S).ravel().tolist(),
                    )
                )
        candidates.sort(reverse=True)
        for j, (_, kind, area, path) in enumerate(candidates[:limit], 1):
            parent = o["parent"]
            if name in attachments:
                group, bounds = attachments[name]
                left, top, right, bottom = bounds[:2] + bounds[4:6]
                x, y = np.asarray(path).reshape(-1, 2).mean(0)
                if left <= x <= right and top <= y <= bottom:
                    parent = group
            regions[f"{name}_{kind}_{j:02}"] = {
                "parent": parent,
                "outline": path,
                "depth": o["depth"] + j / 1000,
                "tilt": area > 9,
                "rounded": area > 75,
            }
    return p


def run(name):
    layout = import_module("folio." + name).layout()
    ref = reference(name)
    p = fit(layout.p, ref)
    n = len(p["surfaces"])
    p = fit(local_shapes(p, layout.detail, ref, layout.attachments), ref)
    out = OUT / name
    out.mkdir(exist_ok=True, parents=True)
    assert all("tone" in v for v in p["surfaces"].values()), [
        k for k, v in p["surfaces"].items() if "tone" not in v
    ]
    path = out / "scene.json"
    path.write_text(dump(p))
    final = render(json.loads(path.read_text()))
    Image.fromarray(final).save(out / "image.png")
    print(
        name,
        n,
        len(p["surfaces"]),
        path.stat().st_size,
        abs(final.astype("f") - reference(name, 256)).mean(),
        flush=True,
    )


if __name__ == "__main__":
    for k in sys.argv[1:] or SOURCES:
        run(k)
