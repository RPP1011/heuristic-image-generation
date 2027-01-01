"""Insert visible facade patches and canopies as independent scene bindings."""

import cv2
import numpy as np

from . import dome_shape, facade_shape


def detect(rgb, gray=None):
    """Use the same small RGB frame as scene search."""
    if min(rgb.shape[:2]) < 10:
        return []
    if gray is None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found = []
    for score, poly, panes in facade_shape.detect(gray):
        found.append(
            (
                "building",
                np.asarray(poly) / gray.shape[::-1],
                facade_shape.RULE,
                score,
                {"extent": "facade patch", "paired_openings": len(panes) // 2},
            )
        )
    for score, poly, evidence in dome_shape.detect(rgb):
        found.append(("umbrella", poly, dome_shape.RULE, score, evidence))
    return found


def insert(rows, size, found, *, trace=False):
    """Preserve families and prior measurements. Put the facade behind objects."""
    from .object_shapes import FORMS, reindex
    from .shape_search import already_present

    if not found:
        return rows
    combined = rows.copy()
    # Insert only between families, including when a previous owner has children.
    order = list(range(len(rows)))
    surfaces = {
        "sky",
        "water",
        "floor",
        "ground",
        "wall",
        "building",
        "ceiling",
        "window",
        "window_pane",
        "horizontal_slats",
    }
    for role, poly, rule, score, evidence in found:
        q = poly * size
        if len(combined) >= 96 or already_present(combined, role, q):
            continue
        behind = {"sky"} if role == "building" else surfaces
        slot = next(
            (
                k
                for k, j in enumerate(order)
                if "parent" not in combined[j][0]
                and combined[j][0].get("role") not in behind
            ),
            len(order),
        )
        info = (
            {
                "method": "RGB rules",
                "inferred_role": role,
                "rule": rule,
                "fit": round(float(score), 5),
                "uncertain": True,
                **evidence,
            }
            if trace
            else rule
        )
        order.insert(slot, len(combined))
        combined.append(({"form": FORMS[role], "role": role}, q, info))
    return reindex(combined, order) if len(combined) > len(rows) else rows
