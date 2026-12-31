"""Learn a bounded union of geometric parts from the prior weak supports."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from profiles.model import N, normalize

OUT = Path("run/partstudy")
TRAIN = Path("run/recurrence")
SUPPORT = Path("cache/recurrence/support")


def aligned(images):
    """Pick a central support and align its neighbors without access to labels."""
    flat = (images >= 0.5).astype(np.float32).reshape(len(images), -1)
    sizes = flat.sum(axis=1)
    assert sizes.min() > 0 and len(flat) >= 2

    def iou(other):
        hits = flat @ other.T
        return hits / (sizes[:, None] + sizes[None, :] - hits)

    direct = iou(flat)
    reverse = iou(flat.reshape(-1, N, N)[:, :, ::-1].copy().reshape(flat.shape))
    agreement = np.maximum(direct, reverse)
    center = int(agreement.mean(axis=1).argmax())
    scores = agreement[center].copy()
    scores[center] = 2
    selected = np.argsort(-scores, kind="stable")[:7]
    flip = reverse[center, selected] > direct[center, selected]
    neighbors = images[selected].copy()
    neighbors[flip] = neighbors[flip, :, ::-1]
    return (images[center] + 2 * neighbors.mean(axis=0)) / 3, selected, flip


def dictionary():
    """Translation is searched by correlation, independent of the input word."""
    # Coordinates increase down the screen, so positive angles turn clockwise.
    for rx in (2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22):
        y, x = np.mgrid[-rx:rx+1, -rx:rx+1]
        for ry in sorted({max(1, round(rx * f)) for f in (1, .8, .6, .4, .22)}, reverse=True):
            for angle in range(0, 180, 180 if rx == ry else 30):
                a = np.deg2rad(angle)
                u = x * np.cos(a) + y * np.sin(a)
                v = y * np.cos(a) - x * np.sin(a)
                mask = ((u / rx)**2 + (v / ry)**2 <= 1 + 1e-9).astype(np.float32)
                yield rx, ry, angle, mask, int(mask.sum())


def fit(field, kernels):
    parts = []
    covered = np.zeros_like(field, dtype=bool)
    for _ in range(8):
        # Subtract the full area after filtering. An off-frame cell costs
        # 0.45 and an already covered cell has zero incremental cost.
        weight = np.where(covered, .45, field).astype(np.float32)
        best = -np.inf
        for rx, ry, angle, mask, area in kernels:
            scores = cv2.filter2D(weight, -1, mask, borderType=cv2.BORDER_CONSTANT)
            _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            gain = round(peak - .45 * area, 3)
            if gain > best:
                best = gain
                params = [x + .5, y + .5, rx, ry, angle]
                update = (x, y, rx, mask)
        if parts and best < 8:
            break
        parts.append(params)
        x, y, r, mask = update
        region = np.pad(covered, r)
        region[y:y+2*r+1, x:x+2*r+1] |= mask.astype(bool)
        covered = region[r:-r, r:-r]
    return parts


def run():
    cv2.setNumThreads(1)
    kernels = list(dictionary())
    spec = json.loads(Path("run/discovery/challenge.json").read_bytes())
    words = spec["words"] + list(spec["lessons"])
    assert len(set(words)) == len(words) == 80
    programs, controls = {}, []
    source_hash = hashlib.sha256()
    for phase, names in (("fit", words[:64]), ("lessons", words[64:])):
        rows = json.loads((TRAIN / (phase + "-scores.json")).read_bytes())
        assert set(rows) == set(names)
        for word in names:
            ids = sorted(rows[word])
            if phase == "lessons":
                assert len(ids) == 8 and set(ids) == set(spec["lessons"][word])
            else:
                assert set(ids) <= set(spec["train"])
            files = [SUPPORT / f"{uid}-{word}.npy" for uid in ids]
            for f in files:
                source_hash.update(f.name.encode() + b"\0" + f.read_bytes())
            images = np.stack([normalize(np.load(path)) for path in files])
            controls.append(images.mean(axis=0))
            field, selected, flip = aligned(images)
            programs[word] = dict(
                ids=ids,
                selected=[ids[i] for i in selected],
                reflected=flip.tolist(),
                parts=fit(field, kernels),
            )
        print(phase, len(names), flush=True)
    assert sum(len(p["ids"]) for p in programs.values()) == 3052
    OUT.mkdir(parents=True, exist_ok=True)
    library = dict(words=words, programs=programs, size=N,
                   fields=["cx","cy","radius_x","radius_y","clockwise_degrees"],
                   kernels=len(kernels), supports_sha256=source_hash.hexdigest())
    (OUT / "library.json").write_text(json.dumps(library, indent=1) + "\n")
    np.savez_compressed(OUT / "control.npz", mean=np.stack(controls))
    print("parts per word", sorted(Counter(len(v["parts"]) for v in programs.values()).items()))


if __name__ == "__main__":
    run()
