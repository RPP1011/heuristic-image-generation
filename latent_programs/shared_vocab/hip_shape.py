"""Experiment only. Reconcile an independently fitted stance with the waist of its own torso."""

import numpy as np

RULE = "paired legs centered under the measured waist"
# Hip, thigh, knee, ankle, repeated in reverse on the opposite edge.
FOLLOW = np.array([1.0, 0.78, 0.54, 0.25, 0.25, 0.54, 0.78, 1.0])


def repair(body, left, right, size):
    """Keep the observed spread and move both sides by the same amount."""
    if len(body) != 10 or len(left) != 8 or len(right) != 8:
        return
    waist = np.asarray(body, dtype=float)[4:6]
    legs = np.asarray([left, right], dtype=float)
    width = waist[1, 0] - waist[0, 0]
    if width <= 0 or np.any(legs[:, 3, 1] <= legs[:, 0, 1]):
        return
    # In this stance the first vertex is shared by the two medial paths.
    # Refuse other topologies and already-centered attachments.
    if not np.allclose(legs[0, 0], legs[1, 0], rtol=0, atol=0.001):
        return
    if legs[0, -1, 0] >= legs[1, -1, 0]:
        return
    offset = waist[:, 0].mean() - legs[:, 0, 0].mean()
    if abs(offset) <= width * 0.25:
        return
    proposal = legs.copy()
    proposal[:, :, 0] += offset * FOLLOW
    np.clip(proposal, 0, size, out=proposal)
    if np.any(np.ptp(proposal[:, :, 0], axis=1) <= 0):
        return
    return proposal, offset / width


def align(rows, size, *, trace=False):
    families = {}
    for j, (a, q, t) in enumerate(rows):
        if a.get("role") == "leg" and "parent" in a:
            families.setdefault(a["parent"], []).append(j)
    updated = rows
    for parent, indices in families.items():
        if len(indices) != 2 or rows[parent][0].get("role") != "person":
            continue
        left, right = indices
        result = repair(rows[parent][1], rows[left][1], rows[right][1], size)
        if result is None:
            continue
        if updated is rows:
            updated = rows.copy()
        outlines, fraction = result
        for j, q in zip(indices, outlines, strict=True):
            a, _, info = rows[j]
            if trace:
                info = {
                    **info,
                    "adjustment": RULE,
                    "hip_shift_in_waist_widths": round(float(fraction), 5),
                }
            else:
                info = info + " + " + RULE
            updated[j] = (a, q, info)
    return updated
