"""CPU recognition using statistics over full frames, with no object box input."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .features import features
from .learn import load, save
from .shapes import factor
from .sources import CACHE, HERE, ROSTER, RUN, load_skill


def splits():
    pools = json.loads((HERE / "pool.json").read_text())
    ids = [
        k for part in [ROSTER, *pools.values()] for row in part.values() for k in row
    ]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate photo across training or test sets")
    return pools


def frame(uid):
    stem = Path("cache/inverse_frames") / f"{uid}-frame"
    with Image.open(stem.with_suffix(".rgb.png")) as f:
        image = np.asarray(f.convert("RGB"))
    with Image.open(stem.with_suffix(".mask.png")) as mask:
        x, y, r, b = mask.getbbox()
        assert np.count_nonzero(mask) == (r - x) * (b - y)
    assert image.shape == (160, 160, 3)
    return image, [v * 1.6 for v in (x, y, r, b)]


def describe(ref, bounds):
    # Match the resolution of the auxiliary full-frame pool before measurements.
    left, top, right, bottom = np.rint(np.asarray(bounds) * len(ref) / 256).astype(int)
    src = ref[top:bottom, left:right]
    h, w = src.shape[:2]
    scale = 160 / max(h, w)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    rgb = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
    x, y = (160 - w) // 2, (160 - h) // 2
    frame = cv2.copyMakeBorder(
        rgb, y, 160 - h - y, x, 160 - w - x, cv2.BORDER_REPLICATE
    )
    summary = features(frame, np.array([x, y, x + w, y + h]) * 1.6)[0]
    lab = cv2.cvtColor(rgb.astype("f") / 255, cv2.COLOR_RGB2Lab)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Texture, direction and palette. Pool over the center and periphery separately.
    Y, X = np.mgrid[:h, :w]
    D = np.hypot((X + 0.5) / w - 0.5, (Y + 0.5) / h - 0.5)
    regions = [D < 1, D < 0.32, D > 0.44, Y < max(1, h // 3), Y > h * 2 // 3]
    regions = [m if m.any() else D < 1 for m in regions]
    grad = []
    tone = []
    for sigma in (0.7, 2.5):
        blur = cv2.GaussianBlur(gray.astype("f"), (0, 0), sigma)
        dx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
        power = np.hypot(dx, dy)
        angle = np.arctan2(dy, dx) % np.pi
        bins = np.floor(angle * 12 / np.pi + 0.5).astype(int) % 12
        for m in regions:
            hist = np.bincount(bins[m], weights=power[m], minlength=12)
            grad.extend((hist + np.roll(hist[::-1], 1)) / (hist.sum() + 1))
            grad.extend(
                [
                    *np.percentile(power[m], [10, 50, 90, 99]),
                    power[m].mean(),
                    power[m].std(),
                ]
            )
    for m in regions:
        for v in [*cv2.split(lab), hsv[:, :, 1]]:
            z = v[m]
            tone.extend([z.mean(), z.std(), *np.percentile(z, [10, 50, 90])])
        hues = np.bincount(
            (hsv[:, :, 0][m] // 10).astype(int), weights=hsv[:, :, 1][m], minlength=18
        )
        tone.extend(hues / (hues.sum() + 1))
    return np.r_[summary, grad, tone], len(summary)


def fit(x, y, names, base_size, weighted=False):
    """Two ridge fits share normalization and fold into a single linear map."""
    if weighted:
        weights = 1 / np.bincount(y)[y]
        weights = weights * len(y) / weights.sum()
        mean = np.average(x, axis=0, weights=weights)
        scale = np.average((x - mean) ** 2, axis=0, weights=weights) ** 0.5 + 1e-6
    else:
        mean = x.mean(0)
        scale = x.std(0) + 1e-6
    a = np.clip((x - mean) / scale, -4, 4)
    target = np.eye(len(names))[y] - 1 / len(names)
    if weighted:
        a *= np.sqrt(weights[:, None])
        target *= np.sqrt(weights[:, None])
    coef = np.zeros((x.shape[1], len(names)))
    for count, reg in [(base_size, 0.1), (a.shape[1], 1.0)]:
        f = a[:, :count]
        beta = np.linalg.solve(f @ f.T + np.eye(len(f)) * reg * count, target)
        coef[:count] += f.T @ beta / 2
    return {"mean": mean, "scale": scale, "coef": coef}


def classify(weights, x):
    return np.clip((x - weights["mean"]) / weights["scale"], -4, 4) @ weights["coef"]


def train_models():
    skill = load_skill()
    pools = splits()
    data = [(k, name, -1) for name, items in pools["labels"].items() for k in items]
    data.extend(
        (uid, name, j) for name, row in ROSTER.items() for j, uid in enumerate(row)
    )
    descriptors = []
    for k, name, j in data:
        args = frame(k) if j < 0 else skill.reference(CACHE / f"{k}.jpg")
        v, base_size = describe(*args)
        if not np.isfinite(v).all():
            raise ValueError(f"Non-finite features for {k}")
        descriptors.append(v)
    x = np.stack(descriptors)
    names = sorted(ROSTER)
    y = np.array([names.index(n) for k, n, j in data])
    folds = np.array([j for k, n, j in data])
    log = {}
    for n in [0, 1, 2, 3, None]:
        src = RUN / "model" if n is None else CACHE / f"fold-{n}"
        dst = RUN / "v2/model" if n is None else CACHE / f"v2-fold-{n}"
        model, w = load(src)
        assert model["names"] == names
        mask = np.ones(len(y), bool) if n is None else folds != n
        w.pop("subject")
        w.update(fit(x[mask], y[mask], names, base_size))
        model["recognizer"] = "ridge"
        model["extra_labels"] = len(data) - sum(map(len, ROSTER.values()))
        save(dst, factor(model), w)
        if n is None:
            continue
        for key, subset in [
            ("teachers_alone", mask & (folds >= 0)),
            ("with_labels", mask),
        ]:
            pred = classify(fit(x[subset], y[subset], names, base_size), x[~mask])
            for (uid, name, _), guess in zip(
                [r for r in data if r[2] == n], pred, strict=True
            ):
                log.setdefault(uid, {"truth": name})[key] = names[guess.argmax()]
    (RUN / "v2/label_control.json").write_text(json.dumps(log, indent=2) + "\n")
    for key in ["teachers_alone", "with_labels"]:
        print(key, sum(v[key] == v["truth"] for v in log.values()), len(log))


if __name__ == "__main__":
    train_models()
