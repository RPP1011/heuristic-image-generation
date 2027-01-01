"""Reject a weaker person hypothesis explained by a detailed foreground part."""

import cv2 as cv
import numpy as np

from .object_shapes import reindex


def resolve(rows, size, shape):
    """An aperture or animal face can yield a false head and torso.

    Only compare earlier figures with later occluders. Demand support for the
    occluder's repeated parts and the spatial coincidence of the apparent head.
    People on beds, in boats or in front of vehicles can overlap extensively.
    """
    if not any(a.get("role") == "person" for a, _, _ in rows):
        return rows
    groups = {}
    roots = []
    for j, (a, _, _) in enumerate(rows):
        root = roots[a["parent"]] if "parent" in a else j
        roots.append(root)
        groups.setdefault(root, {}).setdefault(a.get("role"), []).append(j)
    scale = np.array(shape[::-1]) / size

    def mask(indices):
        m = np.zeros(shape, "uint8")
        for k in indices:
            q = np.rint(np.asarray(rows[k][1]) * scale).astype("i4")
            cv.fillPoly(m, [q], 1)
        return m

    skip = set()
    for j, entity in groups.items():
        if rows[j][0].get("role") != "person":
            continue
        for k, parts in groups.items():
            if k <= j:
                continue
            name = rows[k][0].get("role")
            if name == "airplane" and len(parts.get("cabin_window", [])) >= 3:
                sites = parts["cabin_window"]
            elif (
                name == "cat"
                and len(parts.get("eye", [])) == 2
                and len(parts.get("ear", [])) == 2
            ):
                sites = parts.get("cat_head", [])
            else:
                continue
            figure = mask([v for ids in entity.values() for v in ids])
            area = figure.sum()
            if area < 12 or (figure & mask([k])).sum() < 0.96 * area:
                continue
            if "person_head" in entity:
                crown = mask(entity["person_head"])
            else:
                crown = figure.copy()
                y = np.where(figure)[0]
                crown[y.min() + max(1, int(np.ptp(y) * 0.4)) :] = 0
            if crown.sum() >= 5 and any(
                (crown & mask([site])).sum() >= 0.60 * crown.sum() for site in sites
            ):
                skip.add(j)
                break
    if not skip:
        return rows
    return reindex(rows, [j for j, root in enumerate(roots) if root not in skip])


def patterned(gray, offers):
    """An overlapping vertical repeat of the whole row suggests a surface motif.

    Only compare shifts smaller than the row height. Independent rows of
    bottles on stacked shelves are compatible with a shelf interpretation.
    """
    if not offers:
        return False
    regions = np.concatenate([item[1][0][1] for item in offers])
    low, high = regions.min(0), regions.max(0)
    x, y, r, b = np.rint(np.r_[low, high] * np.tile(gray.shape[::-1], 2)).astype(int)
    height = b - y
    if r - x < 4 or height < 4:
        return False
    patch = gray[y:b, x:r]
    if np.std(patch) < 1:
        return False
    top = max(y - height + 1, 0)
    search = gray[top : b + height - 1, max(0, x - 2) : r + 2]
    scores = cv.matchTemplate(search, patch, cv.TM_CCOEFF_NORMED)
    offsets = np.abs(np.arange(len(scores)) + top - y)
    return bool(np.any(scores[offsets >= 0.5 * height] >= 0.8))
