"""Merge independent proposals in camera coordinates. Never infer an occupant from a seat."""

import numpy as np

from . import directional, upper_shape
from .shape_checks import verify

FORMS = {
    "chair": "wood",
    "chair_slat": "wood",
    "chair_leg": "wood",
    "chair_back": "wood",
    "seat": "fabric",
    "person": "fabric",
    "person_head": "skin",
    "leg": "navy",
}


def already_present(rows, role, anchor):
    """Suppress repeated claims on the same head or backrest, including across scales."""
    lo, hi = anchor.min(0), anchor.max(0)
    center = (lo + hi) * 0.5
    for i, (part, outline, _) in enumerate(rows):
        if part.get("role") != role:
            continue
        if role == "person":
            head = next(
                (
                    q
                    for child, q, _ in rows[i + 1 :]
                    if child.get("parent") == i and child.get("role") == "person_head"
                ),
                None,
            )
            if head is not None:
                if np.linalg.norm(center - head.mean(0)) < 0.8 * max(
                    np.ptp(head[:, 0]), hi[0] - lo[0]
                ):
                    return True
                continue
            # An earlier connected silhouette can include the entire body.
            a, b = outline.min(0), outline.max(0)
            if a[0] <= center[0] <= b[0] and a[1] <= center[1] < a[1] + 0.4 * (
                b[1] - a[1]
            ):
                return True
        else:
            parts = [outline] + [
                q for child, q, _ in rows[i + 1 :] if child.get("parent") == i
            ]
            existing = np.vstack(parts)
            a, b = existing.min(0), existing.max(0)
            common = np.maximum(0, np.minimum(hi, b) - np.maximum(lo, a)).prod()
            if common > 0.5 * min((b - a).prod(), (hi - lo).prod()):
                return True
    return False


def append(items, scale, method, options):
    count = 0
    for score, parts, *evidence in sorted(options, key=lambda row: -row[0]):
        role, shape = parts[0]
        anchor = parts[1][1] if role == "person" else shape
        if already_present(items.rows, role, anchor * scale):
            continue
        # Reserve space for the independent partial-arm pass.
        if len(items.rows) + len(parts) > 90:
            continue
        root = items.add(
            role,
            FORMS[role],
            shape * scale,
            method,
            fit=round(float(score), 4),
            **(evidence[0] if evidence else {}),
        )
        if root is None:
            continue
        for name, q in parts[1:]:
            items.add(name, FORMS[name], q * scale, method, root)
        count += 1
        if count >= 4:
            break
    return count


SHOULDERS = "independent shoulder contours"
DIRECTIONS = "recurring head and shoulder directions"


def selected(rows, first=0):
    """Choose complete families after duplicate suppression, preserving older bindings."""
    kept = list(rows[:first])
    indices = {i: i for i in range(first)}
    for j, (part, q, trace) in enumerate(rows[first:], first):
        if "parent" in part:
            parent = part["parent"]
            if parent not in indices:
                continue
            part = {**part, "parent": indices[parent]}
        elif (
            trace["rule"] == SHOULDERS
            and trace["fit"] < 0.99
            or trace["rule"] == DIRECTIONS
            and (trace["repeat"] < 1.30 or trace["fit"] < 3.50)
        ):
            continue
        indices[j] = len(kept)
        kept.append((part, q, trace))
    return kept


def refine(gray, items, first, stats, *, experimental=False):
    """Retain diagnostics on rejected roots. Preserve unrelated earlier pieces."""
    scale = items.size / gray.shape[1::-1]
    stats["verification"] = verify(gray, items, first)
    stats["shoulder_pairs"] = append(items, scale, SHOULDERS, upper_shape.propose(gray))
    stats["direction_matches"] = append(
        items,
        scale,
        DIRECTIONS,
        directional.propose(gray),
    )
    if experimental:
        # This candidate search failed transfer. Keep it isolated for comparison.
        from . import seat_shape

        stats["supported_rails"] = append(
            items,
            scale,
            "uprights between rail and termination",
            seat_shape.propose(gray),
        )
    else:
        keep = selected(items.rows, first)
        stats["discarded_pieces"] = len(items.rows) - len(keep)
        items.rows[:] = keep


def _covers_family(row, parts, size):
    """A loose foliage estimate can cover a fully measured foreground shape."""
    import cv2

    part, polygon, _ = row
    if part.get("role") != "canopy":
        return False
    canopy = np.asarray(polygon, dtype="f")
    return all(
        cv2.pointPolygonTest(canopy, (float(x), float(y)), False) >= 0
        for _, shape, *_ in parts
        for x, y in shape * size
    )


def insert_families(
    rows, size, found, *, trace=False, foreground=False, visible_rim=False
):
    """Insert normalized families behind earlier claims unless their rims are visible."""
    from .object_shapes import FORMS, reindex

    if not found:
        return rows
    combined = rows.copy()
    order = list(range(len(rows)))
    behind = {
        "sky",
        "water",
        "ground",
        "wall",
        "floor",
        "building",
        "ceiling",
        "window",
        "window_pane",
        "horizontal_slats",
        "dining_table",
        "plate",
    }
    for score, parts, rule, details in sorted(found, key=lambda a: -a[0]):
        name, outline = parts[0]
        if len(combined) + len(parts) > 96 or already_present(
            combined, name, outline * size
        ):
            continue
        # A complete rim already identified as a cup or plate is
        # competing evidence for the same vessel, even when filled.
        if name == "bowl" and any(
            already_present(combined, role, outline * size) for role in ("cup", "plate")
        ):
            continue
        # Position independent of score across different categories.
        if name in ("chair", "kite", "airplane"):
            back = behind - {"plate", "dining_table"}
        elif name == "dining_table":
            back = behind - {"plate"}
        else:
            back = behind
        slot = next(
            (
                k
                for k, j in enumerate(order)
                if "parent" not in combined[j][0]
                and combined[j][0].get("role") not in back
                # Both arcs and the lower wall are visible. A broad canopy
                # cannot hide the complete family including the measured rim.
                and not (visible_rim and _covers_family(combined[j], parts, size))
                # An unnamed enclosing frame is behind visible signal lenses.
                and not (
                    name == "traffic_light"
                    and combined[j][0].get("role") is None
                    and combined[j][0].get("form") == "panel"
                    and np.all(np.ptp(combined[j][1], axis=0) > 0.9 * np.asarray(size))
                )
            ),
            len(order),
        )
        if foreground:
            slot = len(order)
        parent = len(combined)
        for j, (role, poly, *owner) in enumerate(parts):
            # A part can name an earlier parent within this same family.
            if owner and (len(owner) != 1 or not 0 <= owner[0] < j):
                raise ValueError("Parent must precede its child in the family")
            binding = {"form": FORMS[role], "role": role}
            if j:
                binding["parent"] = parent + (owner[0] if owner else 0)
            info = (
                {
                    "method": "grayscale rules",
                    "inferred_role": role,
                    "rule": rule,
                    "fit": round(float(score), 4),
                    "uncertain": True,
                    **details,
                }
                if trace
                else rule
            )
            order.insert(slot + j, len(combined))
            combined.append((binding, poly * size, info))
    return reindex(combined, order) if len(combined) > len(rows) else rows
