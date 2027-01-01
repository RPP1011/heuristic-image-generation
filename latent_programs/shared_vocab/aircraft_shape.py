"""Find projected airframes by their long central spar and off-axis appendages."""

import cv2
import numpy as np


def _silhouettes(gray):
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (3, 3), 0.7)
    fine = cv2.Canny(blurred, 14, 35, L2gradient=True)
    if cv2.mean(fine[: max(1, h // 3)])[0] > 32:
        return
    for threshold, k in [(35, 3), (78, 3), (48, 5), (78, 5)]:
        edges = (
            fine
            if threshold == 35
            else cv2.Canny(blurred, threshold * 0.4, threshold, L2gradient=True)
        )
        joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((k, k), "u1"))
        for c in cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            x, y, u, v = cv2.boundingRect(c)
            if min(x, y, w - x - u, h - y - v) < 1 or u < 23 or v < 5 or u < 1.12 * v:
                continue
            area = cv2.contourArea(c)
            if area < 38:
                continue
            hull = cv2.convexHull(c)
            solidity = area / cv2.contourArea(hull)
            thin, long = sorted(cv2.minAreaRect(c)[1])
            if not 0.24 < solidity < 0.76 or thin * 7 < long:
                continue
            bend = cv2.arcLength(c, True) / cv2.arcLength(hull, True)
            if not 1.08 < bend < 2.05:
                continue
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [c], -1, 1, -1)
            fill = cv2.countNonZero(mask) / (u * v)
            if not 0.18 < fill < 0.59 or (
                long < 1.65 * thin and (bend < 1.30 or solidity > 0.61 or fill > 0.43)
            ):
                continue
            # An isolated object needs a quiet exterior and an interior
            # distinct from it. Neither condition depends on sky color.
            pad = max(5, int(0.12 * u))
            collar = cv2.dilate(mask, np.ones((2 * pad + 1,) * 2, "u1")) - cv2.dilate(
                mask, np.ones((5, 5), "u1")
            )
            if cv2.mean(fine, mask=collar)[0] > 8:
                continue
            core = cv2.erode(mask, np.ones((3, 3), "u1"))
            pixels = gray[core > 0]
            if pixels.size < 20:
                continue
            exterior = gray[collar > 0]
            spread = exterior.std()
            recovery = abs(pixels - exterior.mean())
            if (
                spread > 19
                or recovery.mean() < max(19, 3.2 * spread)
                or (recovery >= 17).mean() < 0.52
            ):
                continue
            # A narrow trail hanging below the candidate can belong to a
            # tethered kite. A full horizon is not evidence of a tether.
            lower = fine[y + v : y + v + int(0.32 * u), x : x + u]
            if (
                np.count_nonzero(lower) > 0.45 * u
                and np.count_nonzero(np.any(lower, axis=0)) < 0.5 * u
                and np.count_nonzero(np.any(lower, axis=1)) > 0.70 * len(lower)
            ):
                continue
            local = mask[y : y + v, x : x + u]
            balance = (local & local[:, ::-1]).sum() / local.sum()
            yield c, (x, y, u, v), fill, balance


def _axis(c, box):
    """Prefer directions carrying a thick, uninterrupted longitudinal chord."""
    x, y, w, h = box
    origin = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    factor = 74 / w
    points = (c.reshape(-1, 2) - origin) * factor
    best = None
    for degree in range(-42, 43, 3):
        co, si = np.cos(np.deg2rad(degree)), np.sin(np.deg2rad(degree))
        rot = np.array([[co, -si], [si, co]])
        q = points @ rot + 54
        m = np.zeros((110, 110), "u1")
        cv2.fillPoly(m, [np.rint(q).astype("i")], 1)
        distance = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        score = (np.minimum(distance, 4) + 1.25 * m).sum(axis=1)
        k = np.argmax(score)
        value = score[k] * (1 - 0.10 * abs(si))
        if best is None or value > best[0]:
            best = value, rot, q, m, distance, k
    _, rot, q, m, distance, k = best
    low = q[:, 0].min()
    length = np.ptp(q[:, 0])
    occupancy = np.count_nonzero(m[k]) / length
    mass = np.minimum(distance[k], 4).sum() / (4 * length)
    return rot, origin, factor, low, length, m, k, occupancy, mass, q


def _shorten(c):
    tol = 0.4
    path = cv2.approxPolyDP(c, tol, True)
    while len(path) > 12:
        tol *= 1.18
        path = cv2.approxPolyDP(c, tol, True)
    return path.reshape(-1, 2).astype(float)


def _underside(c, rot, origin, factor, low, length, m, k):
    # Require central fuselage crossing the main span with a tail at
    # least two body widths away. Reject a second full-size crossing.
    center = int(low + length * 0.5)
    reach = int(length * 0.13)
    body = m[:, center - reach : center + reach]
    ys = np.flatnonzero(body.any(axis=1))
    if np.ptp(ys) < length * 0.46 or np.mean(body[ys[0] : ys[-1]].any(axis=1)) < 0.96:
        return
    width = m.sum(axis=1)
    aft = (abs(np.arange(len(m)) - k) > 0.14 * length) & (width > 0.25 * length)
    if not aft.any() or np.max(width[aft]) > 0.51 * length:
        return
    sweep = np.flatnonzero(aft)
    if np.ptp(sweep) > 0.1 * length:
        return
    bar = m[sweep]
    if not (bar[:, : center - reach].any() and bar[:, center + reach :].any()):
        return
    parts = [("airplane", _shorten(c) + 0.5)]
    nose = int(length * 0.08)
    for lo, hi in [(0, center - nose), (center + nose, m.shape[1])]:
        z = m[:, lo:hi].copy()
        z[abs(np.arange(len(m)) - k) > 0.13 * length] = 0
        outlines = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not outlines:
            return
        poly = _shorten(max(outlines, key=cv2.contourArea))
        if len(poly) < 3 or np.ptp(poly[:, 0]) < 0.3 * length:
            return
        parts.append(
            ("aircraft_wing", (poly + [lo, 0] - 54) @ rot.T / factor + origin + 0.5)
        )
    return 1.0, parts


def _rooted(poly, role, rot, origin, factor, low, length, m, k):
    """Follow the same connected projection inward to its root at the fuselage."""
    aligned = (poly - origin - 0.5) * factor @ rot + 54
    top = int(aligned[:, 1].mean() < k)
    tail = role == "tail_fin"
    middle = float(aligned[:, 0].mean())
    left = middle < low + 0.5 * length
    # A fin can approach the narrow end of the body more closely than a
    # wing can approach the thicker midsection. Keep the tip-connected
    # component within the corresponding longitudinal strip.
    axis = np.arange(len(m))
    height = (k - axis) * (1 if top else -1)
    inner = 0.01 if tail else 0.04
    active = m.copy()
    active[height < inner * length] = 0
    if tail:
        towards = (axis - low if left else low + length - axis) / length
        active[:, towards > 0.255] = 0
    else:
        active[:, abs(axis - middle) > 0.27 * length] = 0
    x, y = np.rint(
        aligned[aligned[:, 1].argmin() if top else aligned[:, 1].argmax()]
    ).astype(int)
    _, labels = cv2.connectedComponents(active)
    idx = labels[y, x]
    if not idx:
        return poly
    shape = max(
        cv2.findContours(
            (labels == idx).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0],
        key=cv2.contourArea,
    )
    # Avoid extending into a long new trunk at the base.
    if cv2.contourArea(shape) < 1 or np.ptp(shape[:, :, 0]) > length * (
        0.31 if tail else 0.52
    ):
        return poly
    path = _shorten(shape)
    if len(path) < 3:
        return poly
    return (path - 54) @ rot.T / factor + origin + 0.5


def _fit(c, box, fill, balance):
    rot, origin, factor, low, length, m, k, occupancy, mass, q = _axis(c, box)
    if occupancy < 0.82 or mass < 0.62:
        # Looking under the fuselage, the longest spar can be the wing
        # span. A second, shorter crossbar marks the horizontal tail.
        if balance < 0.55 or fill > 0.32 or occupancy < 0.75 or mass < 0.38:
            return
        return _underside(c, rot, origin, factor, low, length, m, k)
    # A narrow through-body with at least one extended projection.
    top = (k - q[:, 1].min()) / length
    below = (q[:, 1].max() - k) / length
    if max(top, below) < 0.135 or min(top, below) < 0.08 or below > 0.35 and top < 0.32:
        return
    parts = []
    limits = [int(k - 0.09 * length), int(k + 0.09 * length)]
    protrusions = []
    for side, band, y_offset in [
        (1, m[: limits[0]], 0),
        (-1, m[limits[1] :], limits[1]),
    ]:
        for cn in cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, _y, w, h = cv2.boundingRect(cn)
            area = cv2.contourArea(cn)
            if area < 4 or h < 3 or area < 0.12 * w * h:
                continue
            pos = (x + w * 0.5 - low) / length
            base = _shorten(cn)
            if len(base) < 3:
                continue
            path = (base + [0, y_offset] - 54) @ rot.T / factor + origin + 0.5
            protrusions.append((side, pos, w / length, h / length, path))
    if len(protrusions) > 5 or not protrusions:
        return
    tail_peak = False
    lobes = []
    for side, position, width, extent, poly in protrusions:
        if (
            side == 1
            and min(position, 1 - position) < 0.23
            and width < 0.34
            and extent < 0.17
        ):
            tail_peak = True
            if width < 0.21 and extent > 0.045 and top < 0.26:
                parts.append(("tail_fin", poly))
        if 0.29 < position < 0.74 and extent > 0.09 and width < 0.51:
            lobes.append((side, position, extent, poly))
    # A wingtip or shadow can resemble a second tail at the nose.
    # Retain the larger supported end projection.
    if len(parts) > 1:
        parts = [max(parts, key=lambda item: cv2.contourArea(item[1].astype("f")))]
    for side, position, extent, poly in lobes:
        if (
            any(side == -s and abs(position - x) < 0.2 for s, x, _, _ in lobes)
            or tail_peak
            and extent > 0.10
            and side == 1
        ):
            parts.append(("aircraft_wing", poly))
    if (
        not tail_peak
        and not parts
        and (mass < 0.735 or len(protrusions) < 2 or fill < 0.28)
    ):
        return
    if below > 0.26 and not parts and max(top, below) > 0.3:
        return
    if top > 0.28 and below > 0.30 and len(parts) < 2:
        return
    if below > 0.25 and top < 0.2 and mass < 0.75:
        return
    # A sharply tilted projection can break left-right balance.
    # In that case require long lobes on both sides of the spar.
    if balance < 0.44 and (len(lobes) < 2 or not parts or min(top, below) <= 0.26):
        return
    score = mass + 0.3 * occupancy + 0.02 * len(parts) + 0.06 * tail_peak
    parts = [
        (r, _rooted(p, r, rot, origin, factor, low, length, m, k)) for r, p in parts
    ]
    return score, [("airplane", _shorten(c) + 0.5), *parts]


def propose(gray):
    """Each airframe is independent. Suppress repeated contour measurements."""
    accepted = []
    options = []
    for c, box, fill, balance in _silhouettes(gray):
        result = _fit(c, box, fill, balance)
        if result is not None:
            options.append((*result, box))
    for score, parts, (x, y, w, h) in sorted(options, key=lambda row: -row[0]):
        center = np.array([x + w * 0.5, y + h * 0.5])
        if any(
            np.linalg.norm(center - other) < 0.4 * max(width, w)
            for other, width in accepted
        ):
            continue
        accepted.append((center, w))
        yield score, parts
