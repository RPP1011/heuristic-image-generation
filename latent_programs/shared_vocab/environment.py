"""Fit nested editable shaded surfaces from a full frame, behind recognized subjects."""

import itertools
from heapq import heappop, heappush

import cv2
import numpy as np

from tabby.program import visibility

from .panels import panels


def visible_frame(lib, latent, shape, offset):
    """Exclude subjects and a guard around their projected silhouette from fitting."""
    h, w = shape
    x, y = offset.astype(int)
    if not latent["instances"]:
        return np.ones(shape, bool)
    scene = lib.expand({k: v for k, v in latent.items() if k != "environment"})
    occupied = (visibility(scene, size=128) > 1).astype("u1")
    guard = cv2.dilate(occupied, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return guard[y : y + h, x : x + w] == 0


def plane(points, values, outline):
    bounds = np.asarray(outline).reshape(-1, 2)
    span = np.maximum(np.ptp(bounds, axis=0), 1)
    uv = (points - (bounds.max(0) + bounds.min(0)) / 2) / span
    a = np.column_stack([np.ones(len(uv)), uv])
    # Shrink poorly constrained slopes. Never extrapolate a high-contrast edge
    # from a sliver of wall visible behind a foreground object.
    gram = a.T @ a + np.diag([0, 0.012, 0.012]) * len(a)
    weights = np.linalg.solve(gram, a.T @ values)
    weights[1:] = weights[1:].clip(-150, 150)
    weights[0] = np.mean(values - uv @ weights[1:], axis=0).clip(0, 255)
    return weights.round().astype(int)


def tone(weights):
    return {
        k: row.tolist()
        for k, row in zip(("base", "across", "down"), weights)
        if k == "base" or np.any(row)
    }


def fit_environment(image, offset, visible, budget=64):
    """Greedy contour splitting. Fit colors only on observed and unoccluded rays.

    Each split peels a coherent signed residual off the current plane and
    fits both children again. The unpeeled plane continues behind its children.
    """
    h, w = image.shape[:2]
    offset = np.asarray(offset, dtype=float)
    if visible.sum() < max(48, h * w * 0.025) or min(h, w) < 10:
        return None
    # Interpolation fills gaps for edge proposals only. No interpolated
    # value enters a material fit. Mask BEFORE any spatial filtering.
    proposal = image.copy()
    proposal[~visible] = 0
    if not visible.all():
        proposal = cv2.inpaint(proposal, (~visible).astype("u1"), 4, cv2.INPAINT_NS)
    inserts = []
    wall = visible.copy()
    # Reserve a budget for rectangular apertures. Their interiors have their
    # own local splits and move together with the rim. Treat them as holes
    # when fitting the supporting wall, so a move exposes a complete plane.
    for x, y, a, b, pad in panels(proposal, visible)[: budget // 3]:
        outer = np.s_[y - pad : y + b + pad, x - pad : x + a + pad]
        inner = np.s_[y : y + b, x : x + a]
        ring = np.ones((b + 2 * pad, a + 2 * pad), bool)
        ring[pad:-pad, pad:-pad] = False
        color = np.median(image[outer][ring], axis=0).round().astype(int).tolist()
        inserts.append(
            (
                inner,
                {
                    "box": [
                        x + offset[0],
                        y + offset[1],
                        x + a + offset[0],
                        y + b + offset[1],
                    ],
                    "rim": [pad, *color],
                },
            )
        )
        wall[outer] = False
    inside = cv2.GaussianBlur(proposal, (5, 5), 1.1).astype("f")
    if inserts:
        proposal[~wall] = 0
        proposal = cv2.inpaint(proposal, (~wall).astype("u1"), 4, cv2.INPAINT_NS)
    outside = cv2.GaussianBlur(proposal, (5, 5), 1.1).astype("f")
    points = np.stack(np.mgrid[:h, :w][::-1], axis=-1) + offset + 0.5
    world = [-1, -1, 257, -1, 257, 257, -1, 257]
    queue = []
    regions = []
    serial = itertools.count()
    panel_ids = set()

    def split(region, parent, mask, depth):
        interior = parent in panel_ids
        proposal = inside if interior else outside
        valid = visible if interior else wall
        yi, xi = np.where(mask)
        y0, x0 = yi.min(), xi.min()
        rect = np.s_[y0 : yi.max() + 1, x0 : xi.max() + 1]
        roi = mask[rect]
        known = roi & valid[rect]
        xy = points[rect]
        outline = region.get("outline", region.get("box", world))
        coefs = plane(xy[known], image[rect][known], outline)
        for k in ("base", "across", "down"):
            region.pop(k, None)
        region.update(tone(coefs))
        if budget == 0 or len(xi) < 55 or depth >= 10 or known.sum() < 40:
            return
        box = np.array(outline).reshape(-1, 2)
        uv = (xy - (box.min(0) + box.max(0)) / 2) / np.maximum(np.ptp(box, axis=0), 1)
        err = proposal[rect] - coefs[0] - uv @ coefs[1:]
        samples = err[known]
        _, vec = np.linalg.eigh(samples.T @ samples)
        field = err @ vec[:, -1]
        # Both highlights and dark objects can be children of an enclosing surface.
        sigma = np.sqrt(np.mean(field[known] ** 2))
        if sigma < 10:
            return
        best = None
        for sign in (1, -1):
            for cutoff in (0.42, 1.08):
                binary = ((sign * field > max(14, sigma * cutoff)) & roi).astype("u1")
                contours, _ = cv2.findContours(
                    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for path in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
                    area = cv2.contourArea(path)
                    if area < 16:
                        break
                    length = cv2.arcLength(path, True)
                    poly = cv2.approxPolyDP(path, max(1.1, length * 0.006), True)
                    if len(poly) < 3:
                        continue
                    # Test the same coarse outline the latent will actually store.
                    child = (
                        cv2.fillPoly(np.zeros(roi.shape, "u1"), [poly], 1).astype(bool)
                        & roi
                    )
                    hit = child & known
                    n = hit.sum()
                    if (
                        n < 20
                        or n < 0.25 * child.sum()
                        or n > known.sum() - 0.1 * known.sum()
                    ):
                        continue
                    delta = err[hit].mean(axis=0)
                    gain = (
                        n
                        * (delta @ delta)
                        / (1 - n / known.sum())
                        / (4 + len(poly)) ** 0.55
                    )
                    if best is None or gain > best[0]:
                        best = (gain, child, poly[:, 0, :] + [x0, y0])
        if best and best[0] > 8400:
            heappush(
                queue,
                (
                    -best[0],
                    next(serial),
                    parent,
                    region,
                    mask,
                    rect,
                    best[1],
                    best[2],
                    depth,
                ),
            )

    root = {}
    split(root, None, np.ones((h, w), bool), 0)
    for area, item in inserts:
        panel_ids.add(len(regions))
        regions.append(item)
        m = np.zeros((h, w), bool)
        m[area] = True
        split(item, len(regions) - 1, m, 1)
    while queue and len(regions) < budget:
        _, _, parent, region, mask, rect, local, poly, depth = heappop(queue)
        child = np.zeros_like(mask)
        child[rect] = local
        # Keep endpoints in the observed frame. Only extend runs that
        # actually follow the frame edge, along its outward normal.
        outline = []
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            start, end = a + offset + 0.5, b + offset + 0.5
            outline.append(start)
            for axis, n in enumerate([w, h]):
                if a[axis] == b[axis] and a[axis] in (0, n - 1):
                    u, v = start.copy(), end.copy()
                    u[axis] = v[axis] = -1 if a[axis] == 0 else 257
                    outline.extend([u, v])
        extent = poly.max(0) - poly.min(0)
        if cv2.contourArea(poly) >= 0.90 * np.prod(extent):
            item = {"box": np.r_[np.min(outline, 0), np.max(outline, 0)].tolist()}
        else:
            item = {"outline": np.array(outline).ravel().tolist()}
        if parent is not None:
            item["parent"] = parent
        if parent in panel_ids:
            panel_ids.add(len(regions))
        regions.append(item)
        split(region, parent, mask & ~child, depth)
        split(item, len(regions) - 1, child, depth + 1)
    if regions:
        # Panels occlude the wall regardless of the order in which the
        # priority queue refined their tone.
        order = sorted(range(len(regions)), key=lambda j: j in panel_ids)
        index = {old: new for new, old in enumerate(order)}
        for r in regions:
            if "parent" in r:
                r["parent"] = index[r["parent"]]
        root["regions"] = [regions[j] for j in order]
    return root


def check_proposal(lib, latent, observed, offset):
    """Check the actual expansion, including orientation and palette, against a local null."""
    from tabby.program import signal

    x, y = offset.astype(int)
    h, w = observed.shape[:2]
    area = np.s_[y : y + h, x : x + w]
    scene = lib.expand(latent)
    known = visibility(scene, size=128)[area] > 1
    if not known.any():
        return {"accepted": False, "pixels": 0}
    actual = observed[known].astype("f")
    proto = signal(scene, size=128)
    estimate = cv2.resize(proto, (256, 256))[area][known]
    mae = float(abs(actual - estimate).mean())
    flat = float(abs(actual - np.median(actual, axis=0)).mean())
    return {
        "pixels": len(actual),
        "mae": round(mae, 3),
        "constant_mae": round(flat, 3),
        "accepted": mae < flat,
    }
