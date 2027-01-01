"""Locate closed frames using line support and corner junctions, independent of interior color."""

from itertools import combinations

import cv2
import numpy as np

from vocab_evidence.features import content_box

from .faces import spans
from .grounding import source_map
from .observe import frame
from .quantize_outline import encode as encode_outline


def segments(g):
    lines = []
    for scale in [1.0, 0.65]:
        l = cv2.createLineSegmentDetector(1).detect(
            cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        )[0]
        if l is not None:
            lines.extend(l.reshape(-1, 2, 2) / scale)
    x = np.array(lines)
    if not len(x):
        return np.empty((0, 2, 2))
    n = np.linalg.norm(x[:, 0] - x[:, 1], axis=1)
    return x[n > min(g.shape) * 0.047][np.argsort(-n[n > min(g.shape) * 0.047])]


def sides(lines):
    d = lines[:, 1] - lines[:, 0]
    ls = lines[(np.abs(d[:, 0]) > np.abs(d[:, 1]) * 3.1) & (np.abs(d[:, 0]) >= 28)]
    out = []
    for r in ls:
        a, b = sorted(r, key=lambda x: x[0])
        m = (b[1] - a[1]) / (b[0] - a[0])
        c = a[1] - a[0] * m
        if any(
            abs(m - u) < 0.045
            and abs(c - v + (m - u) * a[0]) < 2
            and l - 6 <= a[0]
            and h + 6 >= b[0]
            for u, v, l, h in out
        ):
            continue
        out.append((float(m), float(c), float(a[0]), float(b[0])))
    return out[:90]


def intersect(h, v):
    m, c = h[:2]
    a, b = v[:2]
    x = (a * c + b) / (1 - m * a)
    return x, m * x + c


def edge(a, b, lines):
    # length of side covered by approximately collinear line segments
    delta = b - a
    d = np.linalg.norm(delta)
    u = delta / d
    p = (lines - a) @ u
    error = np.abs((lines - a) @ np.array([-u[1], u[0]]))
    good = (error.max(1) < 4.25) & ((np.abs(p[:, 0] - p[:, 1])) > 10)
    if not good.any():
        return 0, 0
    v = p[good]
    seen = (np.linspace(0, d, 30)[:, None] >= v.min(1) - 2) & (
        np.linspace(0, d, 30)[:, None] <= v.max(1) + 2
    )

    # Match actual corner endpoints near both ends.
    corner = np.mean([np.exp(-np.min(np.abs(v - k)) / 8) for k in [0, d]])
    return seen.any(1).mean(), corner


def candidates(g):
    lines = segments(g)
    h = sides(lines)
    v = sides(lines[:, :, ::-1])
    seen = set()
    result = []
    for t, b in combinations(h, 2):
        if abs(t[0] - b[0]) > 0.24:
            continue
        start = min(t[2], b[2])
        end = max(t[3], b[3])
        w = end - start
        if w < 44 or min(t[3], b[3]) - max(t[2], b[2]) < w * 0.32:
            continue
        x = (start + end) / 2
        if t[0] * x + t[1] > b[0] * x + b[1]:
            b, t = t, b
        height = (b[0] - t[0]) * x + b[1] - t[1]
        if height < 40 or w < 0.55 * height or w > 2.8 * height:
            continue
        left = []
        right = []
        for vert in v:
            a, c = intersect(t, vert)
            d, f = intersect(b, vert)
            if min(vert[3], f) - max(vert[2], c) < 0.33 * max(
                height, vert[3] - vert[2]
            ):
                continue
            if abs(min(a, d) - start) < 0.22 * w:
                left.append((vert, (a, c), (d, f)))
            if abs(max(a, d) - end) < 0.22 * w:
                right.append((vert, (a, c), (d, f)))
        for l, tl, bl in left:
            for r, tr, br in right:
                if abs(l[0] - r[0]) > 0.18:
                    continue
                q = np.array([tl, tr, br, bl])
                if np.any(q < 0) or np.any(q > np.array(g.shape[::-1])):
                    continue
                if q[:, 1].min() < 2:
                    continue
                if not cv2.isContourConvex(q.astype("f")):
                    continue
                if len(seen) >= 15000:
                    return sorted(result, key=lambda r: -r[0])
                key = tuple((q.flatten() / 3).round())
                if key in seen:
                    continue
                seen.add(key)
                support, corners = zip(*[edge(q[i - 1], q[i], lines) for i in range(4)])
                if (
                    min(support) < 0.57
                    or np.mean(support) < 0.77
                    or np.mean(corners) < 0.34
                ):
                    continue
                area = cv2.contourArea(q.astype("f"))
                # high score for four long coherent edges
                score = area**0.34 * np.mean(support) ** 2 * (0.45 + np.mean(corners))
                result.append((score, q, support))
    return sorted(result, key=lambda r: -r[0])


def select(results):
    keep = []
    for s, q, e in results:
        a = cv2.contourArea(q.astype("f"))
        if any(
            np.prod(
                np.maximum(
                    0, np.minimum(q.max(0), p.max(0)) - np.maximum(q.min(0), p.min(0))
                )
            )
            > 0.3 * min(a, cv2.contourArea(p.astype("f")))
            for _, p, _ in keep
        ):
            continue
        keep.append((s, q, e))
        if len(keep) == 12:
            break
    return sorted(keep, key=lambda r: r[1][:, 0].mean())


def detect(rgb):
    """Search a fixed working scale and map the intersections to input edges."""
    h, w = rgb.shape[:2]
    if min(h, w) < 32 or min(h, w) < 0.15 * max(h, w):
        return []
    scale = 640 / max(w, h)
    size = (round(w * scale), round(h * scale))
    resized = cv2.resize(
        rgb, size, interpolation=cv2.INTER_LANCZOS4 if scale > 1 else cv2.INTER_AREA
    )
    work = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    return [
        (q * np.array([w, h]) / size, np.round(support, 3).tolist())
        for _, q, support in select(candidates(work))
    ]


def outline_encoding(rgb, version, guide=None, *, rules=False):
    """Use real outlines in the input coordinate frame, never appearance clusters."""
    x, y, r, b = crop = content_box(rgb)
    image = rgb[y:b, x:r]
    view, offset = frame(image)
    scale = np.array(view.shape[1::-1]) / np.array([r - x, b - y])
    z = {"vocabulary": version, "instances": [], "structure": {}}
    items = []
    if rules:
        if guide is not None:
            raise ValueError("RGB rules cannot consume a guide")
        from .room_rules import segment

        items, report = segment(image, detect(image))
    elif guide is None:
        for outline, support in detect(image):
            items.append(
                (
                    {"form": "panel"},
                    outline,
                    {"method": "four supported edges", "support": support},
                )
            )
    else:
        from hashlib import sha256

        if sha256(rgb.tobytes()).hexdigest() not in guide["inputs"]:
            raise ValueError("Reviewed geometry belongs to a different photo")
        for row in guide["pieces"]:
            part = dict(row)
            outline = np.array(part.pop("outline"), float).reshape(-1, 2)
            outline *= np.array([r - x, b - y]) / guide["size"]
            uncertain = part.pop("uncertain", False)
            items.append(
                (
                    part,
                    outline,
                    {
                        "method": "reviewed outline",
                        **({"uncertain": True} if uncertain else {}),
                    },
                )
            )
        if "views" in guide:
            z["structure"]["views"] = guide["views"]
    pieces = []
    if items:
        z["structure"]["pieces"] = pieces
    trace = {}
    # A nearer object owns the visible evidence. Preserve the original contour
    # separately so a query can also report what it occludes.
    ownership = np.zeros(rgb.shape[:2], np.uint8)
    for j, (part, outline, evidence) in enumerate(items):
        if j >= 96:
            raise ValueError("Too many outline pieces")
        part["outline"] = (
            encode_outline(outline, scale, offset)
            if rules
            else np.rint(outline * scale + offset).astype(int).ravel().tolist()
        )
        pieces.append(part)
        poly = outline + [x, y]
        evidence["polygon"] = poly.round(3).ravel().tolist()
        cv2.fillPoly(
            ownership, [np.rint((poly - 0.5) * 256).astype("i4")], j + 1, shift=8
        )
    for j, (_, _, evidence) in enumerate(items):
        ys, xs = np.where(ownership[y:b, x:r] == j + 1)
        evidence["pixels"] = len(ys)
        evidence["spans"] = spans(ys + y, xs + x) if len(ys) else []
        trace[f"/structure/pieces/{j}"] = evidence
    source = source_map(rgb, crop, view, offset, trace, z)
    if rules:
        source["rule_tests"] = report
    return z, source
