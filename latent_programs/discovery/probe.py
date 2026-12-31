"""Post-freeze decoder check. This never changes the review archive."""

import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

from .corpus import OUT
from .generate import plan
from .geometry import corners, decode, edit
from .review import tasks


def check(job):
    key, (kind, terms, seed) = job
    cv2.setNumThreads(1)
    z = plan(" ".join(terms), seed)
    with zipfile.ZipFile(OUT / "images.zip") as arc:
        original = np.asarray(Image.open(io.BytesIO(arc.read(key + ".png"))))
    assert np.array_equal(original, decode(json.loads(json.dumps(z)))), key
    group = z["groups"][0]
    # Move the first group's most central part. Tie breaks use stored order.
    j, part = min(
        enumerate(group["parts"]), key=lambda x: x[1]["x"] ** 2 + x[1]["y"] ** 2
    )
    moved = edit(z, "one", 0, j, x=part["x"] + 8)
    changed = np.any(decode(moved) != original, axis=2)
    allowed = np.zeros_like(changed)
    for item in [part, moved["groups"][0]["parts"][j]]:
        xy = corners(group, item, {})
        left, top = (np.floor(xy.min(0) / 4).astype(int) * 4).clip(0, z["side"])
        right, bottom = (np.ceil(xy.max(0) / 4).astype(int) * 4).clip(0, z["side"])
        allowed[top:bottom, left:right] = True
    return {
        "id": key,
        "set": kind,
        "part": j,
        "type": part["type"],
        "changed": int(changed.sum()),
        "outside": int((changed & ~allowed).sum()),
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(check, tasks().items(), chunksize=4))
    summary = {
        k: {
            "replayed": len(items),
            "visible": sum(x["changed"] > 0 for x in items),
            "outside_pixels": sum(x["outside"] for x in items),
            "median_changed": float(np.median([x["changed"] for x in items])),
        }
        for k in ("base", "novel", "pair")
        if (items := [x for x in rows if x["set"] == k])
    }
    print(summary)
    (OUT / "probe.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n"
    )
