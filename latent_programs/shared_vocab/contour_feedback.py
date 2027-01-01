"""Experimental image feedback for structural outlines, independent of scoring.

A current outline predicts locations and directions of edges. Each pass asks
the image for support along those normals and reconciles the answers in a
small constrained least-squares system. The latent retains only vertices.
"""

import cv2 as cv
import numpy as np

ROUND = {"orange", "apple", "donut", "sports_ball", "clock", "pizza", "bowl"}
RULE = "iterated outline support"


def _directions(image):
    g = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    # The same image evidence can be queried by every proposal.
    g = cv.GaussianBlur(g, (3, 3), 0.7)
    gx = cv.Sobel(g, cv.CV_32F, 1, 0, scale=0.125)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1, scale=0.125)
    magnitude = cv.magnitude(gx, gy)
    scale = magnitude * 0.55 + cv.blur(magnitude, (11, 11)) + 3
    return np.stack((gx / scale, gy / scale), -1)


def _step(field, current, original, unit, locked, radius, obstacle):
    """Search near predicted boundaries, weighting support by alignment."""
    n = len(original)
    other = np.roll(current, -1, axis=0)
    v = other - current
    length = np.linalg.norm(v, axis=1)
    normal = v[:, ::-1] * [1, -1] / np.maximum(length[:, None], 0.01)
    # Work between vertices, avoiding junctions. The next iteration samples
    # the updated positions and normals, including at linked corners.
    t = (np.arange(8) + 0.5) / 8
    mid = current[:, None] + t[:, None] * v[:, None]
    offsets = np.linspace(-radius, radius, 9)
    grid = mid[:, :, None] + normal[:, None, None] * offsets[:, None] * unit
    pos = (grid.reshape(-1, len(offsets), 2) - 0.5).astype("f")
    support = cv.remap(field, pos, None, cv.INTER_LINEAR).reshape(grid.shape)
    score = np.abs((support * normal[:, None, None]).sum(-1))
    score -= 0.4 * np.abs((support * normal[:, None, None, ::-1] * [1, -1]).sum(-1))
    if obstacle is not None:
        hidden = cv.remap(obstacle, pos, None, cv.INTER_NEAREST).reshape(score.shape)
        score[hidden > 0] = 0
        score[hidden[:, :, 4] > 0] = 0
    best = np.argmax(score - 0.16 * (offsets / radius) ** 2, axis=-1)
    strength = np.take_along_axis(score, best[..., None], axis=2)[..., 0]
    weight = np.maximum(strength - 0.3, 0) * np.minimum(length[:, None] / unit, 1.3)
    # A corner has two incident segments. Solve for one displacement shared
    # by both, penalizing drift from the starting shape and abrupt bends.
    basis = np.eye(n)
    nxt = np.roll(basis, -1, axis=0)
    interp = basis[:, None] * (1 - t[:, None]) + nxt[:, None] * t[:, None]
    design = (interp[..., None] * normal[:, None, None]).reshape(n * len(t), -1)
    drift = (current - original).ravel() / unit
    target = offsets[best].ravel() + design @ drift
    lap = np.kron(basis - nxt, np.eye(2))
    prior = 0.48 * np.eye(2 * n) + 0.5 * lap.T @ lap
    free = ~locked.ravel()
    x = design[:, free]
    rhs = x.T * weight.ravel()
    shift = np.zeros_like(drift)
    shift[free] = np.linalg.solve(
        rhs @ x + prior[free][:, free], rhs @ target + 0.18 * drift[free]
    )
    revised = original + unit * np.clip(shift.reshape(-1, 2), -0.48, 0.48)
    return revised


def _valid(q, original, torso):
    if torso:
        a, b = np.split(q, 2)
        return bool(np.all(a[:, 0] < b[::-1, 0]))
    before, after = [cv.contourArea(poly.astype("f")) for poly in (original, q)]
    return 0.65 * before < after < 1.45 * before and cv.isContourConvex(q.astype("f"))


def rounds(rows, size, image, *, passes=3, trace=False):
    """Yield the full scene after each measurement pass. Never add or relabel a part."""
    if not 1 <= passes <= 8:
        raise ValueError("Use between one and eight passes")
    frame = np.array(image.shape[1::-1])
    ratio = frame / np.asarray(size)
    field = None
    heads = {
        a["parent"]: np.asarray(q) * ratio
        for a, q, _ in rows
        if a.get("role") == "person_head" and "parent" in a
    }
    states = [rows.copy() for _ in range(passes)]
    for j, (part, poly, info) in enumerate(rows):
        name = part.get("role")
        torso = name == "person"
        start = np.asarray(poly, float) * ratio
        locked = np.zeros_like(start, bool)
        if torso and j in heads and len(poly) in (10, 12):
            head = heads[j]
            unit = np.ptp(head[:, 0])
            a, b = np.split(start, 2)
            if np.any(np.diff(a[:, 1]) < 0) or np.any(np.diff(b[:, 1]) > 0):
                continue
            if not _valid(start, start, True):
                continue
            # Fix the attachment and the vertical levels of shoulders,
            # torso and feet. Only the two flanks can move.
            locked[[0, -1]] = True
            locked[:, 1] = True
        elif name in ROUND and len(poly) >= 8 and _valid(start, start, False):
            unit = np.ptp(start, axis=0).min() / 3
        else:
            continue
        if unit < 2.5:
            continue
        if field is None:
            field = _directions(image)
        obstacle = None
        for later, shape, _ in rows[j + 1 :]:
            if later.get("parent") == j:
                continue
            if obstacle is None:
                obstacle = np.zeros(image.shape[:2], "u1")
            cv.fillPoly(
                obstacle, [np.rint(np.asarray(shape) * ratio - 0.5).astype("i4")], 1
            )
        current = start
        for k in range(passes):
            candidate = _step(field, current, start, unit, locked, 0.28, obstacle)
            candidate = np.clip(candidate, 0, frame)
            if _valid(candidate, start, torso):
                current = candidate
            if np.array_equal(current, start):
                continue
            detail = (
                {**info, "adjustment": RULE, "pass": k + 1}
                if trace
                else info + " + " + RULE
            )
            states[k][j] = (part, current / ratio, detail)
    yield from states
