"""Reverse image evidence lookup. All masks are diagnostics in input coordinates."""

import math
from hashlib import sha256

import numpy as np


def verify_photo(rgb, source):
    if (
        list(rgb.shape[1::-1]) != source["size"]
        or sha256(rgb.tobytes()).hexdigest() != source["rgb_sha256"]
    ):
        raise ValueError("Photo differs from the image that was encoded")


def evidence_mask(size, measurement):
    """Conservatively reserve match boxes and contrast bands. Runs own thin strips."""
    w, h = size
    mask = np.zeros((h, w), bool)

    def fill(x, y, r, b):
        mask[
            max(0, math.floor(y)) : max(0, math.ceil(b)),
            max(0, math.floor(x)) : max(0, math.ceil(r)),
        ] = True

    if "spans" in measurement:
        for y, a, b in measurement["spans"]:
            mask[y, a:b] = True
    elif "box" in measurement:
        fill(*measurement["box"])
    elif "bands" in measurement:
        for band in measurement["bands"]:
            fill(*band)
    else:
        for x, y, r, b in measurement["segments"]:
            if x != r and y != b:
                raise ValueError("Expected axis-aligned run")
            fill(min(x, r) - 1, min(y, b) - 1, max(x, r) + 1, max(y, b) + 1)
    return mask


def reverse_map(source):
    """Return a boolean array of unclaimed pixels, with exporter padding excluded."""
    w, h = source["size"]
    x, y, r, b = source["content_box"]
    free = np.zeros((h, w), bool)
    free[y:b, x:r] = True
    evidence = source.get("measurements")
    rows = (
        evidence.values()
        if evidence is not None
        else (e["evidence"] for e in source["entities"])
    )
    for measurement in rows:
        if "spans" in measurement:
            for row, l, u in measurement["spans"]:
                free[row, l:u] = False
        else:
            free &= ~evidence_mask((w, h), measurement)
    return free


def coverage(source):
    x, y, r, b = source["content_box"]
    total = (b - y) * (r - x)
    free = int(reverse_map(source).sum())
    return {
        "content_pixels": total,
        "mapped": total - free,
        "unmapped": free,
        "unmapped_fraction": round(free / total, 6),
    }


def export_residual(source, rgb, out):
    """Export a review mask separately. No pixel values enter the latent."""
    import json
    from pathlib import Path

    from PIL import Image

    verify_photo(rgb, source)
    dest = Path(out)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Use an empty output directory")
    dest.mkdir(parents=True, exist_ok=True)
    free = reverse_map(source)
    display = rgb.copy()
    display[~free] = [90, 90, 90]
    x, y, r, b = source["content_box"]
    Image.fromarray(display[y:b, x:r]).save(dest / "unmapped.png")
    Image.fromarray(free).save(dest / "mask.png")
    result = coverage(source)
    (dest / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
