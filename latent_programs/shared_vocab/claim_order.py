"""Resolve conflicting claims on a small object, a visible head and foliage."""

import cv2 as cv
import numpy as np

from .object_shapes import reindex

FOLIAGE = {"canopy", "plant"}


def resolve(rows, size, shape, *, reject=True, foliage=True):
    """Keep attached pieces together and preserve relative order of foregrounds."""
    roles = {part.get("role") for part, _, _ in rows}
    if "person_head" not in roles:
        return rows
    if not (roles & FOLIAGE or len(roles - {"person", "person_head", "leg"})):
        return rows
    owners = {}
    pieces = {}
    heads = {}
    for j, (part, _, _) in enumerate(rows):
        owner = owners[part["parent"]] if "parent" in part else j
        owners[j] = owner
        pieces.setdefault(owner, []).append(j)
        if part.get("role") == "person_head" and rows[owner][0].get("role") == "person":
            heads[owner] = j
    if not heads:
        return rows
    scale = np.asarray(shape[::-1]) / size
    masks = {}

    def footprint(j):
        if j not in masks:
            v = np.zeros(shape, np.uint8)
            for k in pieces.get(j, [j]):
                pts = np.rint((np.asarray(rows[k][1]) * scale - 0.5) * 256).astype("i4")
                cv.fillPoly(v, [pts], 1, shift=8)
            masks[j] = v.astype(bool)
        return masks[j]

    # A closed small object occupying the supposed head and fitting inside
    # the proposed person can have generated the crown response itself.
    denied = set()
    if reject:
        for k in pieces:
            if rows[k][0].get("role") not in {
                "bottle",
                "donut",
                "orange",
                "apple",
                "bowl",
                "cup",
                "clock",
                "sports_ball",
            }:
                continue
            obj = footprint(k)
            for j, head in heads.items():
                crown = footprint(head)
                if np.count_nonzero(crown & obj) <= 0.7 * crown.sum():
                    continue
                if np.count_nonzero(footprint(j) & obj) > 0.5 * obj.sum():
                    denied.add(j)
    # The foliage search bridges gaps between lobes. Its interpolated
    # interior is not evidence for hiding an independently found figure.
    move = {}
    if foliage:
        for k in pieces:
            if rows[k][0].get("role") not in FOLIAGE:
                continue
            for j in heads:
                if j < k and j not in denied and np.any(footprint(j) & footprint(k)):
                    move[k] = min(move.get(k, j), j)
    if not move and not denied:
        return rows
    order = [j for j in range(len(rows)) if owners[j] not in denied]
    order.sort(key=lambda j: (move.get(owners[j], j), owners[j] not in move))
    return reindex(rows, order)
