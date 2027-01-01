"""Find head and shoulder arrangements, including profiles, in luminance."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1] / "run/shared_vocab"
GRID = 13
CX, CY = 6, 4
STEPS = 5
SCALES = (6, 7.25, 8.75, 10.5, 12.75, 15.5, 18.8, 22.8, 27.6, 33.5, 40.5, 49, 60, 73)


def field(g):
    """Six unsigned orientations and two signed components per cell."""
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    m, a = cv2.cartToPolar(dx, dy)
    a *= 6 / np.pi
    i = a.astype("i")
    t = a - i
    h = np.empty((*g.shape, 8), "f")
    h.fill(0)
    x = np.arange(m.size)
    weights = m**0.7
    h.reshape(-1, 8)[x, i.ravel() % 6] = ((1 - t) * weights).ravel()
    h.reshape(-1, 8)[x, (i.ravel() + 1) % 6] = (t * weights).ravel()
    denom = np.maximum(1, m) ** 0.3
    h[:, :, 6] = dx / denom
    h[:, :, 7] = dy / denom
    cells = cv2.GaussianBlur(h, (7, 7), 1.05)[::2, ::2]
    energy = cv2.blur((cells[:, :, :6] ** 2).sum(-1), (3, 3))
    return np.clip(cells / np.sqrt(energy[:, :, None] + 4), -0.78, 0.78)


def pyramid(g, scales=SCALES):
    for d in scales:
        if d > min(g.shape) * 0.78:
            break
        factor = STEPS * 2 / d
        scaled = cv2.resize(
            g,
            None,
            fx=factor,
            fy=factor,
            interpolation=cv2.INTER_LINEAR if factor >= 1 else cv2.INTER_AREA,
        )
        yield np.pad(field(scaled), ((CY, GRID - 1 - CY), (CX, CX), (0, 0))), d


def candidates(gray, template, minimum=0.0, limit=10, *, scales=SCALES):
    proposals = []
    for cells, d in pyramid(gray, scales):
        scores = cv2.matchTemplate(cells, template, cv2.TM_CCORR)
        best = cv2.dilate(scores, np.ones((5, 5), "u1"))
        yy, xx = np.where((scores >= minimum) & (scores == best))
        for index in np.argsort(-scores[yy, xx])[:limit]:
            v, u = yy[index], xx[index]
            x, y = (np.array([u, v]) + 0.25) * d / STEPS - 0.5
            proposals.append(
                (float(scores[v, u]), x, y, d, cells[v : v + GRID, u : u + GRID].copy())
            )
    out = []
    for p in sorted(proposals, key=lambda r: -r[0]):
        if any(
            (p[1] - x) ** 2 + (p[2] - y) ** 2 < (0.72 * max(p[3], d)) ** 2
            for _, x, y, d, _ in out
        ):
            continue
        out.append(p)
        if limit is not None and len(out) >= limit:
            break
    return out


@lru_cache(maxsize=1)
def tables():
    data = json.loads((HERE / "profile_votes.json").read_bytes())
    return [np.array(w, "f") / data["units"] for w in data["votes"]]


def proposals(gray, *, include_marginal=False, peaks=None):
    """Check every distinct peak above the minimum, including in dense groups."""
    from .relative_shape import votes

    a, b = tables()
    w = b + 0.35 * a
    minimum = 3.8 if include_marginal else 4.04
    if peaks is None:
        peaks = candidates(gray, w, minimum=minimum, limit=None)
    for raw, x, y, d, patch in peaks:
        if raw < minimum:
            continue
        comparisons = float(votes(gray, x, y, d).sum())
        score = raw + 0.18 * comparisons
        first_pass = raw >= 4.04 and score >= (4.45 if d >= 10 else 4.65)
        if not first_pass and not (include_marginal and d >= 12.75 and score >= 4.0):
            continue
        regions = patch * w
        yield (
            score,
            x,
            y,
            d,
            {
                "first_pass": first_pass,
                "edge_score": round(raw, 5),
                "relative_score": round(comparisons, 5),
                "direction_votes": {
                    part: round(float(section.sum()), 5)
                    for part, section in [
                        ("crown", regions[:4]),
                        ("jaw", regions[4:7]),
                        ("shoulders", regions[7:]),
                    ]
                },
            },
        )


def directional_fit(gray, x, y, size, turns=0):
    """Fit a head at one orientation, varying the center by two cells per axis."""
    a, b = tables()
    weights = b + 0.35 * a
    size = float(size)
    axis = np.arange(-18, 19, dtype="f") / 10
    dx0, dy0 = np.meshgrid(axis, axis + 0.4)
    for _ in range(turns):
        dx0, dy0 = -dy0, dx0
    h, w = gray.shape
    u = float(x) + size * dx0
    v = float(y) + size * dy0
    patch = cv2.remap(gray, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cells = field(patch)
    cells[((u < 0) | (u >= w) | (v < 0) | (v >= h))[::2, ::2]] = 0
    score = cv2.matchTemplate(cells, weights, cv2.TM_CCORR)[1:6, 1:6]
    j, i = np.unravel_index(score.argmax(), score.shape)
    dx, dy = i - 2, j - 2
    for _ in range(turns):
        dx, dy = -dy, dx
    return (
        float(score[j, i]),
        float(x + dx * size / STEPS),
        float(y + dy * size / STEPS),
        size,
    )


def align(gray, x, y, d):
    """Repeat the directional fit across three scales around the same center."""
    from .relative_shape import votes

    fits = [
        directional_fit(gray, x, y, float(d * factor)) for factor in (0.83, 1.0, 1.2)
    ]
    best = max(fits, key=lambda row: row[0])
    return [s for s, *_ in fits], float(votes(gray, *best[1:]).sum())


def aligned_support(gray, x, y, d, shoulders, sides, evidence):
    """Test agreement across neighboring scales without changing the emitted pose."""
    if d < 12.75:
        return False
    strengths, relative = align(gray, x, y, d)
    score = (
        0.5 * (np.mean(strengths) + evidence["edge_score"])
        + 0.12 * evidence["relative_score"]
        + 0.06 * relative
        + 0.16 * shoulders
        + 0.2 * sides.sum()
    )
    evidence.update(
        scale_votes=np.round(strengths, 5).tolist(),
        aligned_vote=round(relative, 5),
        agreement=round(float(score), 5),
    )
    return bool(score >= 4.65 and (shoulders > 0.16 or score >= 4.8))


def fit_body(gray, x, y, d):
    """Fit a body at a single head estimate, independent of the score cutoff."""
    from .figures import stance, torso
    from .shape_checks import shoulder_support

    body, shoulders = torso(gray, x, y, d)
    sides = shoulder_support(gray, np.stack([body[:5], body[5:][::-1]]), d)
    support, legs, limbs = stance(gray, x, y, d)
    standing = y + 4 * d < len(gray) and support > 0.22 and min(limbs) > 0.14
    theta = np.arange(12) * np.pi / 6
    head = np.column_stack([x + 0.51 * d * np.sin(theta), y - 0.61 * d * np.cos(theta)])
    parts = [("person", body), ("person_head", head)]
    if standing:
        parts.extend(("leg", q) for q in legs)
    return (
        [(r, np.clip(p, 0, gray.shape[1::-1])) for r, p in parts],
        shoulders,
        sides,
        support,
        standing,
    )


def propose(gray, *, peaks=None):
    """Use extra shoulder and stance support for small and weakly defined heads."""
    for score, x, y, d, evidence in sorted(
        proposals(gray, include_marginal=True, peaks=peaks), key=lambda r: -r[0]
    ):
        parts, shoulders, sides, support, standing = fit_body(gray, x, y, d)
        cropped = y + 4.6 * d >= len(gray)
        # When one flank is occluded, look for strong directional evidence
        # or a sustained silhouette on the opposite side. Check extent too.
        contour = (
            sides.mean() > 0.50
            or sides.max() > 0.75
            or (shoulders > 0.30 and sides.mean() > 0.28)
        )
        supported = shoulders > 0.20 and contour and (standing or cropped)
        primary = evidence["first_pass"] and (supported or (d >= 10 and score >= 4.76))
        if not primary and not aligned_support(
            gray, x, y, d, shoulders, sides, evidence
        ):
            continue
        yield (
            score,
            parts,
            {
                **evidence,
                "shoulder_support": round(float(shoulders), 4),
                "edge_fractions": sides.round(4).tolist(),
                "stance_support": round(float(support), 4),
            },
        )
