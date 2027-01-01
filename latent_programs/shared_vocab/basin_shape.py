"""Locate open toilets from the geometry of nested openings at two scales.

A full opening needs an annular lip and a raised cover at a compatible hinge.
A narrow aperture needs a broad convex pan surrounding it. Geometry comes
from contours, including the anisotropic projections of circular openings.
"""

from typing import NamedTuple

import cv2 as cv
import numpy as np


class Oval(NamedTuple):
    x: float
    y: float
    minor: float
    major: float
    angle: float
    level: float
    dark: bool
    fit: float
    convex: float
    width: int
    height: int

    def points(self, n=12, scale=1.0):
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        a = np.deg2rad(self.angle)
        x, y = (
            np.cos(th) * self.minor * 0.5 * scale,
            np.sin(th) * self.major * 0.5 * scale,
        )
        return np.column_stack(
            [
                self.x + np.cos(a) * x - np.sin(a) * y,
                self.y + np.sin(a) * x + np.cos(a) * y,
            ]
        ).astype("f")


def ovals(g):
    """A gray-level sweep only proposes closed contours, in both polarities."""
    g = cv.GaussianBlur(g, (3, 3), 0.65)
    for t in range(12, 249, 12):
        for q in cv.findContours(
            (g < t).astype("u1"), cv.RETR_LIST, cv.CHAIN_APPROX_NONE
        )[0]:
            x, y, w, h = cv.boundingRect(q)
            if (
                min(w, h) < 4
                or max(w, h) > 110
                or max(w, h) > 3 * min(w, h)
                or len(q) < 8
                or x <= 0
                or y <= 0
                or x + w >= g.shape[1]
                or y + h >= g.shape[0]
            ):
                continue
            area = cv.contourArea(q, oriented=True)
            if abs(area) < 0.43 * w * h:
                continue
            center, axes, angle = cv.fitEllipse(q)
            minor, major = axes
            if not 2 < minor <= major < 120:
                continue
            fit = abs(area) * 4 / (minor * major * np.pi)
            if fit < 0.9:
                continue
            convex = abs(area) / cv.contourArea(cv.convexHull(q))
            if convex >= 0.88:
                yield Oval(*center, *axes, angle, t, area < 0, fit, convex, w, h)


def profile(g, oval, scales):
    """Polar sampling in coordinates of the fitted ellipse."""
    xy = oval.points(40)
    c = np.array([oval.x, oval.y])
    loc = c + (xy - c) * np.asarray(scales)[:, None, None]
    return cv.remap(
        g, loc.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )


def pans(openings, surfaces):
    """Small drain surrounded by a broad, roughly equiaxed pan."""
    for pan in surfaces:
        if (
            min(pan.width, pan.height) < 32
            or pan.minor < 0.55 * pan.major
            or pan.convex < 0.9
        ):
            continue
        for drain in openings:
            if drain.minor < 4 or drain.major < 6 or abs(pan.level - drain.level) > 15:
                continue
            if (
                not 0.09 < drain.major / pan.major < 0.28
                or not 0.07 < drain.minor / pan.minor < 0.28
            ):
                continue
            dist = np.hypot(
                (pan.x - drain.x) / pan.width, (pan.y - drain.y) / pan.height
            )
            if dist < 0.26:
                score = 0.5 * (pan.convex + drain.convex)
                yield (
                    score,
                    [("toilet", pan.points()), ("toilet_drain", drain.points())],
                )


def rims(g, openings):
    """Measure both transitions of the ring at 40 positions around the aperture."""
    for p in openings:
        if (
            p.minor < 8
            or p.major < 16
            or p.width * 1.4 < p.height
            or p.convex < 0.9
            or p.fit < 0.91
        ):
            continue
        a, b, c, d, e, f, z = profile(g, p, [0.7, 0.88, 1.14, 1.3, 1.5, 1.72, 1.9])
        wall = np.maximum(c, d)
        inner = np.mean(wall - np.maximum(a, b) > 14)
        outer = np.mean(np.maximum(d, e) - np.minimum(f, z) > 10)
        if inner < 0.9 or outer < 0.6 or outer + inner < 1.6:
            continue
        if np.mean(abs(np.diff(profile(g, p, [0.25, 0.5, 0.75]), axis=1))) > 8:
            continue
        yield 0.5 * (inner + outer), p


def lid(g, opening):
    """Test upright ellipses hinged along the rear semicircle of the rim."""
    u, v = opening.x, opening.y
    w, h, m = opening.width, opening.height, opening.major
    r, k, width, height, slope = np.meshgrid(
        np.arange(-1.2, 1.21, 0.15),
        [-0.18, 0.0, 0.18],
        [0.7, 0.9, 1.1, 1.3, 1.5],
        [1.06, 1.28, 1.5, 1.75],
        [-0.33, 0, 0.33],
    )
    r, k, width, height, slope = [a.ravel() for a in (r, k, width, height, slope)]
    x = u + m * (r - slope * height * 0.5)
    y = v + m * k - 0.75 * h * np.sqrt(np.maximum(0, 1 - r**2)) - height * 0.5 * m
    keep = (
        (width < height * 1.06)
        & (y - height * m * 0.5 >= -2)
        & (x >= 0)
        & (x < g.shape[1])
        & (abs(r) + width * 0.5 < 1.85)
        & (abs(r) * m + width * m * 0.5 > w * 0.35)
    )
    x, y, w, h, s = [a[keep, None] for a in (x, y, width * m, height * m, slope)]
    if not x.size:
        return None
    th = np.linspace(0.83 * np.pi, 2.17 * np.pi, 36)
    dy = np.sin(th) * h * 0.5
    dx = np.cos(th) * w * 0.5 + dy * s

    def sample(scale):
        return cv.remap(
            g,
            (x + dx * scale).astype("f"),
            (y + dy * scale).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    a, b, c, d = [sample(f) for f in (0.43, 0.80, 0.94, 1.14)]
    edge = 0.4 * b + 0.6 * c - d
    score = (
        np.mean(np.clip(edge / 30, -0.6, 1.0), axis=1)
        - np.minimum(0.15, a.std(1) / 300)
        + 0.10 * w.ravel() / m
    )
    j = score.argmax()
    th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    dy = h[j, 0] * 0.5 * np.sin(th)
    return score[j], np.column_stack(
        [x[j, 0] + w[j, 0] * 0.5 * np.cos(th) + s[j, 0] * dy, y[j, 0] + dy]
    ).astype("f")


def smooth_cover(g, polygon):
    """A coherent cover has stronger edges at its boundary than in its interior."""
    center = polygon.mean(0)

    def inside(f):
        q = np.rint(center + f * (polygon - center)).astype("i4")
        return cv.fillConvexPoly(np.zeros(g.shape, "u1"), q, 1).astype(bool)

    middle = inside(0.75)
    boundary = inside(1.15) & ~middle
    if not middle.any() or not boundary.any():
        return False
    gradient = cv.magnitude(cv.Sobel(g, -1, 1, 0), cv.Sobel(g, -1, 0, 1)) / 8
    return gradient[boundary].mean() > 2 * (1 + gradient[middle].mean())


def raised(g, openings):
    candidates = sorted(rims(g, openings), reverse=True)
    checked = []
    for ring, opening in candidates:
        if any(
            np.hypot(opening.x - x, opening.y - y) < 0.3 * opening.major
            for x, y in checked
        ):
            continue
        checked.append((opening.x, opening.y))
        cover = lid(g, opening)
        if cover is None:
            continue
        support, top = cover
        if support < 0.6 or ring + support < 1.60 or not smooth_cover(g, top):
            continue
        rim = opening.points(scale=1.5)
        hull = cv.convexHull(np.vstack([rim, top]))
        tolerance = 0.02 * opening.major
        while len(hull) > 12:
            hull = cv.approxPolyDP(hull, tolerance, True)
            tolerance *= 1.5
        yield (
            0.5 * (ring + min(1, support)),
            [
                ("toilet", hull[:, 0]),
                ("toilet_lid", top),
                ("toilet_rim", rim),
                ("toilet_opening", opening.points()),
            ],
        )


def frontal(surfaces):
    """Backlit bowls can lose ring polarity. Require a single adjoining
    silhouette containing a lid and a smaller aperture above a narrow foot.
    """
    for body in surfaces:
        if not 1.6 * body.width < body.height < 3 * body.width or body.width < 16:
            continue
        w = body.width
        aligned = [q for q in surfaces if abs(q.x - body.x) < 0.18 * w]
        for lid in aligned:
            if (
                lid.convex < 0.93
                or lid.level <= body.level
                or not 0.7 * w < lid.width < 1.15 * w
                or not 0.9 * lid.width < lid.height < 1.6 * lid.width
                or abs(lid.y - lid.height * 0.5 - (body.y - body.height * 0.5))
                > 0.22 * w
            ):
                continue
            for hole in aligned:
                if not (
                    0.35 * w < hole.width < 0.82 * w
                    and 0.55 * hole.width < hole.height < 1.2 * hole.width
                    and abs((hole.y - 0.5 * hole.height) - (lid.y + 0.5 * lid.height))
                    < 0.25 * w
                    and hole.level > body.level
                    and abs(hole.y - body.y - 0.25 * body.height) < 0.25 * w
                ):
                    continue
                for foot in aligned:
                    if not (
                        0.3 * w < foot.width < 0.72 * w
                        and foot.width < foot.height < w
                        and abs(
                            (foot.y - 0.5 * foot.height) - (body.y + 0.5 * body.height)
                        )
                        < 0.2 * w
                    ):
                        continue
                    hull = cv.convexHull(
                        np.vstack([lid.points(), body.points(), foot.points()])
                    )
                    root = cv.approxPolyDP(hull, 0.06 * w, True)[:, 0]
                    if len(root) <= 12:
                        yield (
                            0.5 * (lid.convex + hole.convex),
                            [
                                ("toilet", root),
                                ("toilet_lid", lid.points()),
                                ("toilet_opening", hole.points()),
                                ("toilet_base", foot.points()),
                            ],
                        )


def propose(gray):
    """Return a single best supported assignment per physical opening."""
    contours = list(ovals(gray))
    # The recess must be darker than its local lip, regardless of absolute intensity.
    openings = [p for p in contours if p.dark]
    surfaces = [p for p in contours if not p.dark]
    proposals = list(pans(openings, surfaces))
    proposals.extend(raised(gray.astype("f"), openings))
    proposals.extend(frontal(surfaces))
    centers = []
    for score, parts in sorted(proposals, key=lambda a: -a[0]):
        q = parts[0][1]
        if any(
            np.linalg.norm(q.mean(0) - c) < 0.35 * np.ptp(q, axis=0).max()
            for c in centers
        ):
            continue
        centers.append(q.mean(0))
        yield (
            float(score),
            [
                (role, np.clip(xy, 0, np.array(gray.shape[1::-1]) - 1).astype("f"))
                for role, xy in parts
            ],
        )


def verify(gray, parts):
    """Independently check narrow-drain proposals for a recessed pan.

    A lone spot on a compact surface also explains fruit, printed signs, and
    buttons on a display. A recessed pan adds a broad inner slope, a distinct
    outer edge, and corresponding surfaces on opposite sides of the opening.
    All three tests operate in coordinates of the projected outer ellipse.
    """
    if not any(role == "toilet_drain" for role, _ in parts):
        return True
    outline = np.asarray(parts[0][1], dtype="f")
    if outline.shape != (12, 2):
        return False
    center = outline.mean(axis=0)
    # Oval.points emits one vertex every 30 degrees. Recover the two axes
    # from the pair a quarter turn apart and inspect 48 common radial cuts.
    a, b = outline[[0, 3]] - center
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rays = np.cos(theta)[:, None] * a + np.sin(theta)[:, None] * b
    radii = np.linspace(0.25, 1.15, 19)
    locations = center + rays * radii[:, None, None]
    samples = cv.remap(
        gray.astype("f"),
        locations.astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    # Compare opposite arcs only inside the pan. An off-axis drain may
    # interrupt a few spokes, but the whole center should not be divided.
    inside = samples[:12]
    if np.mean(np.abs(inside[:, :24] - inside[:, 24:])) > 35:
        return False
    # A gradual rise toward the lip, followed by the sharper outer step.
    inner = np.max(samples[3:14] - samples[:11], axis=0)
    outer = np.max(samples[10:-2] - samples[12:], axis=0)
    return bool(np.mean(inner > 10) > 0.5 and np.mean(outer > 30) >= 0.75)
