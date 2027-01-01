"""Can the subject extent be inferred without a class or a known layout?"""

import json
from functools import lru_cache

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .audit import input_frame
from .encode import encode
from .learn import box, load
from .sources import CACHE, HERE, ROSTER, RUN, load_skill


@lru_cache(1)
def proposals():
    result = []
    for w in [12, 20, 32, 44, 58, 72, 86, 96]:
        for h in [12, 20, 32, 44, 58, 72, 86, 96]:
            if w / h > 5 or h / w > 5:
                continue
            for x in np.unique(np.linspace(0, 96 - w, 9).round().astype(int)):
                for y in np.unique(np.linspace(0, 96 - h, 9).round().astype(int)):
                    result.append([x, y, x + w, y + h])
    return np.array(result)


def area(r):
    return np.prod(np.maximum(0, r[:, 2:] - r[:, :2]), 1)


def overlaps(rectangles, box):
    a = np.column_stack(
        [np.maximum(rectangles[:, :2], box[:2]), np.minimum(rectangles[:, 2:], box[2:])]
    )
    overlap = area(a)
    return overlap / (area(rectangles) + area(box[None]) - overlap + 1e-8)


def integral_mean(field, boxes):
    integral = cv2.integral(field, sdepth=cv2.CV_64F)
    x, y, r, b = boxes.T
    return (integral[y, x] + integral[b, r] - integral[y, r] - integral[b, x]) / area(
        boxes
    )[:, None]


def measures(ref, bounds):
    x, y, r, b = np.rint(2 * np.array(bounds)).astype(int)
    rgb = cv2.resize(ref[y:b, x:r], (96, 96), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb.astype("f") / 255, cv2.COLOR_RGB2Lab)
    med = np.median(lab.reshape(-1, 3), 0)
    delta = np.linalg.norm(lab - med, axis=2)
    gray = lab[:, :, 0]
    edge = np.hypot(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    )
    channels = [*cv2.split(lab), delta, edge]
    for sigma in (2, 7, 18):
        channels.append(
            np.linalg.norm(lab - cv2.GaussianBlur(lab, (0, 0), sigma), axis=2)
        )
    z = np.stack(channels, axis=2).astype("f")
    normalized = (z - z.mean((0, 1))) / (z.std((0, 1)) + 1.0e-4)
    fields = np.concatenate([normalized, normalized**2], 2)
    p = proposals()
    center = (p[:, :2] + p[:, 2:]) / 2
    size = p[:, 2:] - p[:, :2]
    inner = p + [3, 3, -3, -3]
    outer = np.clip(p + [-4, -4, 4, 4], 0, 96)
    mu = integral_mean(fields, p)
    core = integral_mean(fields, inner)
    wide = integral_mean(fields, outer)
    a = area(p)[:, None]
    i = area(inner)[:, None]
    o = area(outer)[:, None]
    rim = (a * mu - i * core) / (a - i)
    border = (o * wide - a * mu) / np.maximum(1, o - a)
    return np.column_stack(
        [
            abs(center - 48),
            size,
            a,
            mu,
            rim,
            border,
            abs(mu - border),
            rim - border,
            core - rim,
        ]
    )


def relative(rect, bounds):
    lt = np.array(bounds[:2])
    wh = np.array(bounds[2:]) - lt
    return ((rect.reshape(2, 2) - lt) / wh * 96).ravel()


def propose(regressor, features):
    scores = regressor.predict(features)
    candidates = proposals()
    top = candidates[scores.argmax()]
    keep = (overlaps(candidates, top) > 0.45) & (scores > scores.max() - 0.075)
    return np.average(candidates[keep], axis=0, weights=np.exp(40 * scores[keep]))


def fit_windows(rows, stride, start=0):
    regressor = ExtraTreesRegressor(
        n_estimators=28,
        max_leaf_nodes=80,
        max_features=0.27,
        random_state=326,
        n_jobs=1,
    )
    return regressor.fit(
        np.vstack([r[1][::stride, start:] for r in rows]),
        np.concatenate([r[2][::stride] for r in rows]),
    )


def run():
    model, weights = load(RUN / "v2/model")
    skill = load_skill()
    data = []
    for name, ids in ROSTER.items():
        for uid in ids:
            s = skill.read(RUN / f"teachers/{uid}/scene.json")
            ref, b = skill.reference(CACHE / f"{uid}.jpg")
            target = relative(box(s, name), b)
            data.append((name, measures(ref, b), overlaps(proposals(), target), target))
    order = skill.read(HERE / "extent_order.json")
    gold = skill.read(HERE / "extent_boxes.json")
    assert {str(k) for ids in order.values() for k in ids} == set(gold)
    extra = []
    for name, ids in order.items():
        for uid in ids:
            ref, b = input_frame(uid)
            target = relative(np.array(gold[str(uid)]), b)
            extra.append(
                (name, measures(ref, b), overlaps(proposals(), target), target)
            )
    outputs = []
    for held, row in order.items():
        train = [r for r in data if r[0] != held]
        regressor = fit_windows(train, 5)
        enlarged = train + [r for r in extra if r[0] != held]
        larger = fit_windows(enlarged, 6)
        contrast = fit_windows(enlarged, 6, 5)
        for uid in row:
            ref, b = input_frame(uid)
            features = measures(ref, b)
            proposal = propose(regressor, features)
            scene, _ = encode(model, weights, ref, b, forced=held)
            guesses = {
                "center": np.array([24, 24, 72, 72]),
                "other_family_mean": np.mean([r[3] for r in train], axis=0),
                "family_mean": np.mean([r[3] for r in data if r[0] == held], axis=0),
                "family_encoder": relative(box(scene, held), b),
                "blind": proposal,
                "expanded_mean": np.mean([r[3] for r in enlarged], axis=0),
                "expanded": propose(larger, features),
                "contrast_only": propose(contrast, features[:, 5:]),
            }
            target = relative(np.array(gold[str(uid)]), b)
            outputs.append(
                {
                    "uid": uid,
                    "held": held,
                    "target": target.tolist(),
                    "boxes": {k: v.tolist() for k, v in guesses.items()},
                    "iou": {
                        k: float(overlaps(v[None], target)[0])
                        for k, v in guesses.items()
                    },
                }
            )
        print(held, flush=True)
    result = {}
    for label in [*order, "all"]:
        sel = [r for r in outputs if label in ("all", r["held"])]
        result[label] = {k: float(np.mean([r["iou"][k] for r in sel])) for k in guesses}
    print(json.dumps(result, indent=2))
    (RUN / "v2/extent.json").write_text(
        json.dumps({"summary": result, "cases": outputs}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
