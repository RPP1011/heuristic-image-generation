"""A bounded geometry-only code. Keep appearance fitting out of this path."""

import cv2
import numpy as np

from .panels import panels


def snap(v):
    return int(4 * round(float(v) / 4))


def repeated_edges(gray, visible, offset, trace=None):
    """Find a run of three or more parallel, equally spaced edges with common extent."""
    edges = cv2.Canny(gray, 48, 110)
    edges[~visible] = 0
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=20, minLineLength=29, maxLineGap=5
    )
    if lines is None:
        return []
    result = []
    for orientation in (0, 1):
        segments = []
        for line in lines.reshape(-1, 4).astype(float):
            (a, b), (c, d) = line.reshape(2, 2)[:, :: 1 if orientation == 0 else -1]
            if abs(d - b) > 0.12 * abs(c - a):
                continue
            pos = (b + d) / 2
            segments.append((pos, min(a, c), max(a, c)))
        segments.sort()
        best = None
        for i, (first, x, r) in enumerate(segments):
            for j, (second, l, u) in enumerate(segments[i + 1 :], i + 1):
                pitch = second - first
                if pitch < 12 or pitch > 96:
                    continue
                left, right = max(x, l), min(r, u)
                count = 2
                locations = [first, second]
                for y, f, t in segments[j + 1 :]:
                    if y - first > pitch * count + 3:
                        break
                    if abs(y - first - pitch * count) > 3:
                        continue
                    start, end = max(left, f), min(right, t)
                    if end - start < 28:
                        continue
                    left, right = start, end
                    count += 1
                    locations.append(y)
                    score = (right - left) * count
                    if best is None or score > best[0]:
                        best = (
                            score,
                            left,
                            right,
                            first,
                            (y - first) / (count - 1),
                            count,
                            locations.copy(),
                        )
                    if count >= 8:
                        break
        if best:
            _, left, right, first, step, count, locations = best
            if trace is not None:
                trace[f"/structure/repeats/{len(result)}"] = {
                    "method": "parallel edges",
                    "segments": [
                        [left, y, right, y] if orientation == 0 else [y, left, y, right]
                        for y in locations
                    ],
                }
            origin = [left, first] if orientation == 0 else [first, left]
            result.append(
                {
                    "axis": "horizontal" if orientation == 0 else "vertical",
                    "origin": [snap(v) for v in origin + offset],
                    "length": snap(right - left),
                    "spacing": snap(step),
                    "count": count,
                }
            )
    return result


def infer_structure(image, offset, visible, trace=None):
    """Quantize geometry in the latent. Keep raw measurements in the optional trace."""
    src = image.copy()
    src[~visible] = 0
    if not visible.all() and visible.any():
        src = cv2.inpaint(src, (~visible).astype("u1"), 4, cv2.INPAINT_NS)
    gray = cv2.cvtColor(cv2.GaussianBlur(src, (5, 5), 1), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    result = {}
    if min(w, h) < 24 or not visible.any():
        return result
    frames = []
    free = visible.copy()
    for x, y, a, b, _ in panels(src, visible):
        if trace is not None:
            trace[f"/structure/panels/{len(frames)}"] = {
                "method": "four edges",
                "box": [x, y, x + a, y + b],
            }
        frames.append(
            {
                "position": [snap(x + a / 2 + offset[0]), snap(y + b / 2 + offset[1])],
                "size": [snap(a), snap(b)],
            }
        )
        free[max(0, y - 4) : y + b + 4, max(0, x - 4) : x + a + 4] = False
    if frames:
        result["panels"] = frames
    # A cross-frame change point needs agreeing contrast in disjoint columns.
    candidates = []
    for y in range(h // 3, 5 * h // 6, 2):
        ext = min(12, y, h - y)
        v = visible[y - ext : y + ext].all(axis=0)
        if v.sum() < 0.42 * w:
            continue
        contrast = gray[y : y + ext, v].mean(0) - gray[y - ext : y, v].mean(0)
        score = abs(np.median(contrast)) * (abs(np.sign(contrast).mean()))
        if score > 10:
            candidates.append((score, y))
    if candidates:
        y = max(candidates)[1]
        result["split"] = snap(y + offset[1])
        if trace is not None:
            ext = min(12, y, h - y)
            valid = visible[y - ext : y + ext].all(axis=0)
            spans = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
            trace["/structure/split"] = {
                "method": "horizontal contrast",
                "segments": [[a, y, b, y] for a, b in spans],
                "bands": [[a, y - ext, b, y + ext] for a, b in spans],
            }
    runs = repeated_edges(gray, free, offset, trace)
    if runs:
        result["repeats"] = runs
    return result


def structural_latent(version, instances, image, offset, visible, trace=None):
    rows = []
    for item in instances:
        row = {
            k: item[k] for k in ("concept", "variant", "part", "mirror") if k in item
        }
        row.update(
            position=[snap(v) for v in item["position"]],
            size=max(4, snap(item["size"])),
        )
        rows.append(row)
    return {
        "vocabulary": version,
        "instances": rows,
        "structure": infer_structure(image, offset, visible, trace),
    }
