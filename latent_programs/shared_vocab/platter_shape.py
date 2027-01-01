"""Find groups of smooth, convex carrot sections in granular meals.

Run on the 160-pixel structural grid. The three threshold passes compete
for the same regions. Only their measured outlines enter the latent.
"""

import cv2 as cv
import numpy as np


def material(rgb):
    # A smooth, strongly pigmented surface is a hypothesis for a cut face.
    hsv = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)
    c = cv.subtract(rgb.max(2), rgb.min(2))
    return np.minimum(c, cv.multiply(hsv[:, :, 1], 0.65))


def pieces(rgb):
    """Yield a feature vector and its measured contour for each isolated patch."""
    # Vector layout: center (0:2), sides (2:4), orientation, area, convexity,
    # compactness, density, core RGB (9:12), hue, core scatter, core texture,
    # exterior scatter, exterior texture, contrast fraction, rim shift, level.
    h, w = rgb.shape[:2]
    response = material(rgb)
    if cv.countNonZero((response > 104).astype("u1")) < 70:
        return
    for level in (80, 112, 136):
        mask = (response > level).astype("u1")
        mask = cv.morphologyEx(
            mask, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        )
        for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            area = cv.contourArea(contour)
            if area < 18 or area > 0.065 * h * w:
                continue
            x, y, a, b = cv.boundingRect(contour)
            if min(a, b) < 5 or max(a, b) > 58:
                continue
            (u, v), (m, n), theta = cv.minAreaRect(contour)
            if min(m, n) < 3 or max(m, n) > 5 * min(m, n):
                continue
            density = area / (m * n)
            if density < 0.45:
                continue
            hull = cv.convexHull(contour)
            convex = area / cv.contourArea(hull)
            if convex < 0.70:
                continue
            compact = 4 * np.pi * area / (cv.arcLength(contour, True) ** 2)
            if compact < 0.3:
                continue
            # Compare material at the center to the edge and the exterior.
            p = max(3, round(min(m, n) * 0.4))
            x0, y0 = max(0, x - p), max(0, y - p)
            img = rgb[y0 : y + b + p, x0 : x + a + p]
            own = np.zeros(img.shape[:2], "u1")
            cv.drawContours(own, [contour], 0, 1, -1, offset=(-x0, -y0))
            inside = cv.erode(own, np.ones((3, 3), "u1"))
            if inside.sum() < 5:
                continue
            core = img[inside > 0].astype("f")
            mean = core.mean(0)
            red, green, blue = mean
            if red - blue < 82 or not 0.12 < (green - blue) / (red - blue) < 0.65:
                continue
            rim = img[own > inside].astype("f")
            near = cv.dilate(own, np.ones((p * 2 + 1, p * 2 + 1), "u1"))
            outer = img[near > own].astype("f")
            if len(outer) < 5:
                continue
            lum = img.mean(2).astype("f")
            grain = cv.absdiff(lum, cv.blur(lum, (3, 3)))
            # Texture contrast between a cut face and a granular surround.
            grad = grain[near > own].mean()
            noise = grain[inside > 0].mean()
            scatter = core.std(0).mean()
            spread = outer.std(0).mean()
            lift = (np.linalg.norm(outer - mean, axis=1) > 50).mean()
            hue = (green - blue) / (red - blue)
            fall = (rim - mean).mean()
            yield (
                np.array(
                    [
                        u,
                        v,
                        m,
                        n,
                        theta,
                        area,
                        convex,
                        compact,
                        density,
                        *mean,
                        hue,
                        scatter,
                        noise,
                        spread,
                        grad,
                        lift,
                        fall,
                        level,
                    ]
                ),
                contour,
            )


def group(raw):
    """Suppress duplicate scales and seek peers of similar size and material."""
    pool = []
    for i, (r, p) in enumerate(raw):
        (
            _x,
            _y,
            m,
            n,
            _angle,
            _area,
            convex,
            compact,
            density,
            red,
            _green,
            blue,
            hue,
            scatter,
            noise,
            spread,
            grain,
            lift,
            _fall,
            level,
        ) = r
        if not (
            0.21 < hue < 0.55
            and blue < 35
            and red > 120
            and scatter < 17
            and noise < 6
            and spread > 16
            and grain > 4
            and lift > 0.52
            and density > 0.52
            and convex > 0.74
            and max(m, n) < 2.75 * min(m, n)
        ):
            continue
        pool.append(
            (
                2 * convex
                + compact
                + density
                + lift * 0.3
                + 0.2 * level / 140
                - scatter / 100,
                i,
            )
        )
    keep = []
    for score, i in sorted(pool, reverse=True):
        row, _p = raw[i]
        if any(
            np.linalg.norm(row[:2] - raw[j][0][:2])
            < 0.5 * (row[5] ** 0.5 + raw[j][0][5] ** 0.5)
            for j in keep
        ):
            continue
        keep.append(i)
    if len(keep) < 3:
        return
    a = np.array([raw[i][0] for i in keep])
    selected = set()
    for k, row in enumerate(a):
        nearby = (
            (np.abs(a[:, 12] - row[12]) < 0.135)
            & (np.abs(a[:, 9] - row[9]) < 57)
            & (a[:, 5] > 0.16 * row[5])
            & (a[:, 5] < 6 * row[5])
        )
        if nearby.sum() >= 3:
            selected.add(keep[k])
    if len(selected) >= 3:
        for i in keep:
            if i in selected:
                yield raw[i]


def detect(gray, image=None):
    """Recover each supported cut face separately at the structural grid scale."""
    if image is None:
        return []
    size = np.asarray(gray.shape[::-1])
    rgb = cv.resize(image, tuple(size), interpolation=cv.INTER_AREA)
    parts = list(group(list(pieces(rgb))))
    if len(parts) < 4 or not granular_surround(rgb, parts):
        return []
    results = []
    median_area = np.median([r[5] for r, _ in parts])
    for r, contour, joined in join_sections(rgb, parts):
        x, y, w, h = cv.boundingRect(contour)
        clipped = x == 0 or y == 0 or x + w == size[0] or y + h == size[1]
        if r[5] < 0.4 * median_area and not clipped:
            continue
        if r[6] < 0.78 and r[7] < 0.45:
            continue
        q = cv.convexHull(contour)
        eps = 0.35
        while len(q) > 12:
            q = cv.approxPolyDP(q, eps, True)
            eps *= 1.5
        outline = q.reshape(-1, 2)
        # Correct for the inset from measuring the centers of interior pixels.
        center = r[:2]
        # A bridged hull already includes the crease, while regions with
        # neighboring similar material are typically eroded by thresholding.
        padding = 0.45 if joined else 2.1 if r[17] < 0.6 else 1.15
        outline = (
            (outline - center) * (1 + padding / max(5, min(r[2:4]))) + center + 0.5
        )
        outline = np.clip(outline / size, 0, 1)
        score = float(0.45 + 0.2 * r[6] + 0.15 * r[7] + 0.08 * r[17])
        results.append(
            (
                score,
                [("carrot", outline)],
                "repeated_cut_faces",
                {
                    "method": "granular surroundings and convex sections",
                    "sections": len(parts),
                },
            )
        )
    return results


def granular_surround(rgb, parts):
    # Verify that the repeated marks contrast with their surroundings.
    a = np.stack([r for r, p in parts])
    if np.median(a[:, 17]) < 0.8 or np.median(a[:, 11]) > 20:
        return False
    # Flat cut faces surrounded by rougher material. Rough toppings such
    # as tomato fragments can have similar color but higher core texture.
    if np.median(a[:, 14]) > 4.5:
        return False
    # Exclude rows of lit windows. Scattered cuts need two-dimensional
    # variation in their centers beyond half the typical short side.
    spread = np.linalg.eigvalsh(np.cov(a[:, :2].T))[0]
    if spread < (0.5 * np.median(a[:, 2:4].min(axis=1))) ** 2:
        return False
    red, g, b = cv.split(rgb.astype("f"))
    grain = np.abs(g - cv.blur(g, (3, 3))) > 4
    mask = np.zeros(g.shape, "u1")
    for r, p in parts:
        cv.drawContours(mask, [p], 0, 1, -1)
    near = cv.dilate(mask, np.ones((27, 27), "u1")) > mask
    light = (b > 45) & ((red - b) < 143) & (g > 100) & (red > g + 6) & (g > b + 7)
    leaves = (g > red * 1.04) & (g > b + 25) & (g > 60)
    light_texture = (light & near & grain).sum()
    leaf_texture = (leaves & near & grain).sum()
    enough_texture = (
        light_texture > 0.13 * near.sum() or leaf_texture > 0.05 * near.sum()
    )
    return enough_texture and light_texture > 0.46 * (light & near).sum()


def join_sections(rgb, parts):
    # Two adjacent cut-face fragments may share a slightly darker crease.
    # Join only across a continuous bridge of the same material.
    response = material(rgb)
    used = set()
    for i, (r, p) in enumerate(parts):
        if i in used:
            continue
        joined = False
        for j in range(i + 1, len(parts)):
            if j in used:
                continue
            t, q = parts[j]
            if np.linalg.norm(r[9:12] - t[9:12]) > 12:
                continue
            if np.linalg.norm(r[:2] - t[:2]) > 1.3 * (r[5] ** 0.5 + t[5] ** 0.5):
                continue
            x, y = np.rint(np.linspace(r[:2], t[:2], 11)).astype(int).T
            if response[y, x].min() < 0.62 * max(r[19], t[19]):
                continue
            p = np.vstack((p, q))
            r = r.copy()
            r[:2] = cv.minAreaRect(p)[0]
            r[5] += t[5]
            joined = True
            used.add(j)
            break
        yield r, p, joined
