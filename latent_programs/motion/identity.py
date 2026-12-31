"""Instance retrieval across 12 views with fixed codec and geometric controls.

Every identity supplies one candidate at the same cyclic target view. Ties
get uniform credit, including completely textureless queries. The cyclic
offsets from the same identity are repeated observations, not independent data.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import codec

OFFSETS = (1, 3, 6)
METHODS = ("color", "detail", "sift")


def windows():
    """Complementary RGB-independent windows, aligned to full codec cells."""
    center = np.zeros((32, 32), bool)
    center[4:28, 4:28] = True
    return {"full": np.ones_like(center), "center": center, "rim": ~center}


def _root_hist(hist):
    return np.sqrt(hist / np.maximum(hist.sum(axis=1, keepdims=True), 1e-12))


def descriptors(grid, book, mask):
    """RGB5 histogram and unsigned orientation energy in a 4x4 spatial grid."""
    c = grid[:, mask]
    keys = (c[:, :, :3].astype(int) // 4) @ [64, 8, 1]
    color = np.stack([np.bincount(k, minlength=512) for k in keys])
    dy, dx = np.gradient(book.reshape(-1, 4, 4), axis=(1, 2))
    angle = np.floor(np.arctan2(dy, dx) * 8 / np.pi).astype(int) % 8
    atoms = np.stack(
        [
            np.bincount(bin_.ravel(), weights=mag.ravel(), minlength=8)
            for bin_, mag in zip(angle, np.hypot(dx, dy), strict=True)
        ]
    )
    e = atoms[grid[..., 3]] * codec.GAIN[grid[..., 4], None]
    e[:, ~mask] = 0
    detail = e.reshape(len(e), 4, 8, 4, 8, 8).sum((2, 4)).reshape(len(e), -1)
    return _root_hist(color), _root_hist(detail)


def features(image, mask, detector):
    """Exclude withheld pixels before SIFT, including inside its support."""
    valid = mask.repeat(4, 0).repeat(4, 1).astype("uint8") * 255
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray[valid == 0] = round(gray[valid != 0].mean())
    support = cv2.erode(valid, np.ones((9, 9), np.uint8))
    points, desc = detector.detectAndCompute(gray, support)
    return np.asarray([p.pt for p in points], np.float32), desc


def match(first, second, matcher):
    """Count distinct, geometrically consistent mutual descriptor matches."""
    x, a = first
    y, b = second
    if len(x) < 4 or len(y) < 4:
        return 0

    def good(u, v):
        return {
            m.queryIdx: (m.trainIdx, m.distance)
            for m, n in matcher.knnMatch(u, v, k=2)
            if m.distance < 0.8 * n.distance
        }

    back = good(b, a)
    mutual = [
        (dist, i, j)
        for i, (j, dist) in good(a, b).items()
        if j in back and back[j][0] == i
    ]
    # SIFT may emit multiple orientations at the same location. Give
    # either pixel at most one vote in the geometric consensus.
    pairs = []
    src, dst = set(), set()
    for _, i, j in sorted(mutual):
        u, v = tuple(x[i]), tuple(y[j])
        if u not in src and v not in dst:
            pairs.append((u, v))
            src.add(u)
            dst.add(v)
    if len(pairs) < 4:
        return 0
    p, q = np.array(sorted(pairs), dtype=np.float32).transpose(1, 0, 2).copy()
    matrix, kept = cv2.estimateAffinePartial2D(
        p, q, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=500, refineIters=0
    )
    if matrix is None:
        return 0
    count = int(kept.sum())
    return count if count >= 4 else 0


def decision(scores, i):
    """Report both true evidence and the strongest competing evidence."""
    top = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-9))
    others = np.flatnonzero(np.arange(len(scores)) != i)
    j = int(others[scores[others].argmax()])
    return {
        "credit": 1 / len(top) if i in top else 0.0,
        "ties": len(top),
        "winner": int(top[0]) if len(top) == 1 else None,
        "true": round(float(scores[i]), 8),
        "rival": j,
        "rival_score": round(float(scores[j]), 8),
    }


def summarize(records, classes):
    n = len(classes)
    ids = np.array([r["id"] for r in records])
    credits = np.array([r["credit"] for r in records])
    scores = np.bincount(ids, credits, minlength=n) / np.bincount(ids, minlength=n)
    same = [r["same_class"] for r in records if "same_class" in r]
    result = {
        "accuracy": float(credits.mean()),
        "per_identity": scores.tolist(),
        "per_class": {
            c: float(scores[classes == c].mean()) for c in sorted(set(classes.tolist()))
        },
        "tied_queries": sum(r["ties"] > 1 for r in records),
        "queries_with_any_evidence": sum(
            max(r["true"], r["rival_score"]) > 0 for r in records
        ),
        "queries_with_true_evidence": sum(r["true"] > 0 for r in records),
    }
    if same:
        result["same_class_accuracy"] = float(np.mean(same))
    return result


def evaluate(rgb, ids, book, classes=None, rotations=None):
    n = len(ids)
    if (
        n < 2
        or len(set(ids)) != n
        or rgb.shape != (n, 12, 128, 128, 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError("expected distinct IDs with 12 RGB uint8 views each")
    names = np.array(classes if classes is not None else ["unlabeled"] * n, dtype=str)
    if names.shape != (n,):
        raise ValueError("expected a class per identity")
    sizes = Counter(names.tolist())
    repeated = (
        [1 / sizes[c] for c in names if sizes[c] > 1] if classes is not None else []
    )
    result = {
        "ids": list(map(str, ids)),
        "classes": names.tolist(),
        "class_counts": dict(sizes),
        "identities": n,
        "queries_per_offset": 12 * n,
        "chance": 1 / n,
        "same_class_queries_per_offset": 12 * len(repeated),
        "same_class_chance": float(np.mean(repeated)) if repeated else None,
        "protocol": "Query every identity i and view q against all identities at (q+offset) mod 12. Equal tie credit. Winner and rival are zero-based indices. Center is the 96x96 square. Rim is its complement. SIFT uses mutual 0.8 ratio matches and at least 4 distinct RANSAC similarity inliers within 3 pixels. Views repeat the same instances. Descriptive subset only.",
        "representations": {
            "color": "Root-normalized 8 x 8 x 8 RGB5 histogram of visible cell means.",
            "detail": "Root-normalized 4 x 4 spatial histogram of gain-weighted pattern gradients in eight unsigned directions.",
            "sift": "SIFT on grayscale codec reconstruction. Fill excluded pixels with visible mean and inset the keypoint mask by 4 px. Mutual ratio filter, unique locations, RANSAC similarity inlier count.",
        },
        "limitations": [
            "Offsets count sampled frames. They do not imply equal camera angles.",
            "The center and rim are geometric controls, not foreground and background labels.",
            "Sequence, class and background can co-vary. Only repeated categories allow a within-class check.",
        ],
        "opencv": cv2.__version__,
        "summary": {},
        "queries": [],
    }
    # Optional camera telemetry is for auditing angular separation only.
    # The retrieval functions receive neither this metadata nor class names.
    if rotations is not None:
        forward = rotations[..., :, 2].astype(float)
        forward /= np.linalg.norm(forward, axis=2, keepdims=True)
        result["forward_angle_p10_median_p90_deg"] = {}
        for step in OFFSETS:
            dot = (forward * np.roll(forward, -step, axis=1)).sum(2)
            gap = np.degrees(np.arccos(dot.clip(-1, 1)))
            result["forward_angle_p10_median_p90_deg"][str(step)] = np.percentile(
                gap, [10, 50, 90]
            ).tolist()
    detector = cv2.SIFT_create(nfeatures=180)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    grid = np.concatenate(
        [
            codec.encode(chunk, book)
            for chunk in np.array_split(rgb.reshape(-1, 128, 128, 3), n)
        ]
    )
    decoded = np.rint(codec.render(grid, book)).astype(np.uint8)
    for region, mask in windows().items():
        color, detail = descriptors(grid, book, mask)
        points = [features(im, mask, detector) for im in decoded]
        result["summary"][region] = {}
        for step in OFFSETS:
            records = {method: [] for method in METHODS}
            for q in range(12):
                v = (q + step) % 12
                a, b = np.arange(n) * 12 + q, np.arange(n) * 12 + v
                votes = {
                    "color": color[a] @ color[b].T,
                    "detail": detail[a] @ detail[b].T,
                    "sift": np.array(
                        [[match(points[i], points[j], matcher) for j in b] for i in a]
                    ),
                }
                for i in range(n):
                    row = {
                        "region": region,
                        "offset": step,
                        "id": i,
                        "query": q,
                        "gallery": v,
                        "keypoints": len(points[a[i]]),
                    }
                    for method, s in votes.items():
                        r = decision(s[i], i)
                        r["id"] = i
                        if repeated and sizes[names[i]] > 1:
                            group = np.flatnonzero(names == names[i])
                            r["same_class"] = decision(
                                s[i, group], int(np.flatnonzero(group == i)[0])
                            )["credit"]
                        records[method].append(r)
                        row[method] = r
                    result["queries"].append(row)
            result["summary"][region][str(step)] = {
                m: summarize(records[m], names) for m in METHODS
            }
    return result


if __name__ == "__main__":
    cv2.setNumThreads(1)
    path = Path("cache/motion/real.npz")
    book = Path("run/book.npy")
    with np.load(path) as f:
        report = evaluate(
            f["rgb"], f["ids"], np.load(book), f.get("classes"), f.get("R")
        )
    report["sha256"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, book)
    }
    Path("run/motion_identity.json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )
    for name, rows in report["summary"].items():
        for step, cols in rows.items():
            print(name, step, {key: round(v["accuracy"], 4) for key, v in cols.items()})
