"""Projection onto one shared geometry library. See PROTOCOL.md."""

import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from partfirst.photos.data import OUT as SOURCE
from partfirst.photos.data import SIZE, WORDS, held, localize, photos

DEST = Path("run/inverse_probe")
ANGLES = np.arange(-40, 41, 5)
N = len(WORDS)
NEUTRAL = [[i, 0, 100, 0, 0] for i in range(N)]


def decode(codes):
    data = subprocess.check_output(
        ["node", "inverse_probe/decode.mjs"], input=json.dumps(codes).encode()
    )
    return np.frombuffer(data, np.uint8).reshape(len(codes), SIZE, SIZE, 4)


def support(rgb):
    """Foreground guess independent of labels, detector and candidate bank."""
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv.setRNGSeed(21)
    cv.grabCut(
        rgb, mask, (5, 5, SIZE - 10, SIZE - 10), None, None, 2, cv.GC_INIT_WITH_RECT
    )
    return mask & 1


def rotate(angle):
    a = np.deg2rad(angle)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def stats(mask):
    xy = np.argwhere(mask)[:, ::-1]
    if not len(xy):
        return np.full(2, (SIZE - 1) / 2), 40
    center = xy.mean(0)
    return center, max(1, np.sqrt(((xy - center) ** 2).sum(1).mean()))


def describe(rgb, mask, angles):
    center, radius = stats(mask)
    # Pose-normalized opacity and contrast, with no background color.
    planes = np.dstack((mask, (rgb.astype("f") - 128) / 128 * mask[:, :, None])).astype(
        "f"
    )
    out = []
    for angle in angles:
        mat = rotate(angle) * (10 / radius)
        patch = cv.warpAffine(
            planes, np.column_stack((mat, 23.5 - mat @ center)), (48, 48)
        )
        out.append(cv.resize(patch, (24, 24), interpolation=cv.INTER_AREA))
    return np.array(out), center, radius


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def index(references):
    templates = [
        describe(pic[:, :, :3], (pic[:, :, 3] > 0).astype(np.uint8), ANGLES)
        for pic in references
    ]
    fields, c, r = map(np.stack, zip(*templates))
    return fields.reshape(-1, 24, 24, 4), c, r


def infer(bank, rgb, mask, appearance=True):
    fields, centers, radii = bank
    query, center, radius = describe(rgb, mask, [0])
    shape = (
        norm(fields[:, :, :, 0].reshape(len(fields), -1))
        @ norm(query[:, :, :, 0].reshape(1, -1)).T
    )
    score = shape.ravel()
    if appearance:
        # Scale both descriptors by the same foreground area as their masks.
        # Color residual contributes its squared distance per unit area.
        a = fields[:, :, :, 1:].reshape(len(fields), -1)
        b = query[:, :, :, 1:].reshape(-1)
        error = (a * a).sum(1) + (b * b).sum() - 2 * (a @ b)
        denom = (fields[:, :, :, 0] ** 2).sum((1, 2)) + (query[:, :, :, 0] ** 2).sum()
        score = score - 0.4 * error / denom
    scores = score.reshape(N, -1)
    anchor = (SIZE - 1) / 2

    def code(i):
        turn = int(ANGLES[scores[i].argmax()])
        scale = int(np.clip(round(100 * radius / radii[i]), 25, 200))
        shift = center - anchor - rotate(turn) @ (centers[i] - anchor) * (scale / 100)
        dx, dy = np.rint(shift * 256 / SIZE).clip(-127, 127).astype(int).tolist()
        return [int(i), turn, scale, dx, dy]

    return code(scores.max(1).argmax()), code


def iou(x, y):
    return float(np.count_nonzero(x & y) / max(1, np.count_nonzero(x | y)))


def score(rows, masks):
    for key in ["free", "fixed_id", "neutral"]:
        codes = [row[key] for row in rows]
        predictions = decode(codes)[:, :, :, 3] > 0
        for row, pred, mask in zip(rows, predictions, masks):
            row[key + "_iou"] = iou(pred, mask)


def summarize(rows):
    means = {
        key: round(float(np.mean([row[key] for row in rows])), 4)
        for key in rows[0]
        if key.endswith("_iou")
    }
    return {
        "n": len(rows),
        "correct": sum(row["free"][0] == row["neutral"][0] for row in rows),
        **means,
    }


def synthetic(bank):
    rng = np.random.default_rng(717)
    targets = [
        [
            i,
            int(rng.integers(-33, 34)),
            int(rng.integers(65, 86)),
            *rng.integers(-16, 17, 2).tolist(),
        ]
        for i in range(N)
    ]
    rows = []
    views = decode(targets)
    for i, pic in enumerate(views):
        rgb = pic[:, :, :3].copy()
        mask = support(rgb)
        free, for_id = infer(bank, rgb, mask)
        rows.append(
            {
                "word": WORDS[i],
                "target": targets[i],
                "free": free,
                "fixed_id": for_id(i),
                "neutral": NEUTRAL[i],
                "support_iou": iou(mask.astype(bool), pic[:, :, 3] > 0),
            }
        )
    score(rows, views[:, :, :, 3] > 0)

    def edited(key):
        return (
            decode([[i, t + 12, s, x, y] for i, t, s, x, y in (r[key] for r in rows)])[
                :, :, :, 3
            ]
            > 0
        )

    for row, pred, true in zip(rows, edited("free"), edited("target")):
        row["edit_iou"] = iou(pred, true)
    return rows


def observations():
    programs = json.loads((SOURCE / "programs.json").read_text())["programs"]
    requested = {}
    for word in WORDS:
        p = programs[word]
        uid = p["anchor"]
        other = min((s for s in p["ids"] if s != uid), key=int)
        assert not held(uid) and not held(other)
        requested[uid, word] = "anchor"
        requested[other, word] = "other"
    for uid, word, image, weak in photos(False):
        if (uid, word) in requested:
            rgb, mask = localize(image, weak)
            yield requested.pop((uid, word)), uid, word, rgb, mask
    assert not requested


def real(bank):
    records = []
    for section, uid, word, rgb, weak in observations():
        i = WORDS.index(word)
        automatic = support(rgb)
        for method, mask, color in [
            ("rgb", automatic, True),
            ("weak", weak, True),
            ("shape", weak, False),
        ]:
            free, for_id = infer(bank, rgb, mask, color)
            row = {
                "section": section,
                "id": uid,
                "word": word,
                "method": method,
                "free": free,
                "fixed_id": for_id(i),
                "neutral": NEUTRAL[i],
                "support_iou": iou(mask, weak),
            }
            records.append((row, weak.astype(bool)))
    rows, masks = zip(*records)
    score(rows, masks)
    return rows


def main():
    cv.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    bank = index(decode(NEUTRAL))
    extracts = {"synthetic": synthetic(bank)}
    print("synthetic", summarize(extracts["synthetic"]), flush=True)
    rows = real(bank)
    for section in ("anchor", "other"):
        for method in ("rgb", "weak", "shape"):
            group = [
                r for r in rows if r["section"] == section and r["method"] == method
            ]
            extracts[f"{section}_{method}"] = group
            print(section, method, summarize(group), flush=True)
    report = {
        "summary": {key: summarize(v) for key, v in extracts.items()},
        "rows": extracts,
    }
    (DEST / "report.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
