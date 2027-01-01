"""Check each structural proposal in isolation before passing it to the scene."""

import cv2
import numpy as np


def shoulder_support(gray, sides, diameter):
    """Across each body flank, test for a contrast peak at the proposed edge.

    Compare a transect through the contour with parallel transects on both
    sides. A nearby stripe or a high-texture patch should not suffice.
    """
    a, b = sides[:, :-1], sides[:, 1:]
    normal = (b - a)[..., [1, 0]] * [1, -1]
    normal /= np.maximum(1e-6, np.linalg.norm(normal, axis=-1, keepdims=True))
    t = np.linspace(0.08, 0.92, 7)[:, None]
    lines = a[:, :, None, :] * (1 - t) + b[:, :, None, :] * t
    # Uniform spacing keeps a brightness ramp from favoring the central pair.
    offsets = np.arange(-5, 6, 2) * 0.15 * diameter
    samples = lines[:, :, :, None, :] + normal[:, :, None, None, :] * offsets[:, None]
    # Pixel differences require signed arithmetic, including for uint8 input.
    strips = cv2.remap(
        gray.astype("f", copy=False),
        samples.reshape(-1, 6, 2).astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    changes = abs(np.diff(strips, axis=1))
    valid = (changes[:, 2] > 6) & (changes[:, 2] > changes[:, [0, 1, 3, 4]].mean(1))
    return valid.reshape(2, -1).mean(1)


def upper_body(gray, body, head, mode):
    """Require both flanks and additional independent evidence for a closed head."""
    diameter = np.ptp(head[:, 0])
    if diameter < 1 or body.shape != (10, 2):
        return False, {"reason": "degenerate outline"}
    smooth = cv2.GaussianBlur(gray.astype("f"), (0, 0), max(0.5, diameter / 23))
    sides = np.stack([body[:5], body[5:][::-1]])
    support = shoulder_support(smooth, sides, diameter)
    evidence = {"edge_fractions": support.round(3).tolist()}
    if mode == "cropped":
        # Without a stance require a majority of each side or strong support
        # on one flank and at least partial support on the other.
        return support.mean() >= 0.6 and min(support) >= 0.4, evidence
    # Distinguish textured interiors from blank round ornaments and stripes.
    # The minor eigenvalue of the gradient tensor measures variation in a
    # second direction. A closed outline has no open-neck evidence.
    axis = np.linspace(-0.28, 0.28, 9)
    grid = np.stack(np.meshgrid(axis, axis), 2)
    xy = grid * diameter + head.mean(0)
    patch = cv2.remap(
        smooth, xy.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    gradients = np.stack(np.gradient(patch), 2).reshape(-1, 2)
    minor, major = np.sqrt(
        np.maximum(0, np.linalg.eigvalsh(gradients.T @ gradients / len(gradients)))
    )
    evidence["interior_axes"] = [round(float(minor), 3), round(float(major), 3)]
    if mode == "closed":
        return min(support) >= 0.4 and minor > max(3, 0.5 * major), evidence
    return min(support) >= 0.4 and minor > 2, evidence


def profile(gray, body):
    """An uninterrupted side as tall as the body often belongs to a rigid panel."""
    width, height = np.ptp(body, axis=0)
    longest = np.max(abs(np.diff(body[:, 1], append=body[0, 1])))
    evidence = {"straight_span": round(float(longest / max(1, height)), 3)}
    if longest > 0.9 * height:
        return False, evidence
    if width < 0.35 * height or longest > 0.75 * height:
        # An upright, narrow silhouette needs evidence that the legs separate.
        mask = np.zeros(gray.shape, "u1")
        cv2.fillPoly(mask, [np.rint(body - 0.5).astype("i4")], 1)
        y = int(body[:, 1].min() + 0.64 * height)
        feet = mask[y : int(body[:, 1].max()) + 1]
        edges = np.diff(np.pad(feet.astype(int), ((0, 0), (1, 1))), axis=1)
        forks = np.sum(edges > 0, axis=1) >= 2
        fraction = forks.sum() / max(1, len(forks))
        evidence["split_stance"] = round(float(fraction), 3)
        if fraction < 0.35:
            return False, evidence
    return True, evidence


def chair(panel, parts):
    if "armrest" in parts:
        # A pair of thin highlights on a wall corner can mimic a seam.
        # A padded armrest must have width and sit inside the supporting panel.
        rail = parts["armrest"]
        span = max(1, np.ptp(panel[:, 0]))
        margin = (
            min(
                rail[:, 0].min() - panel[:, 0].min(),
                panel[:, 0].max() - rail[:, 0].max(),
            )
            / span
        )
        v = rail[1] - rail[0]
        normal = np.array([-v[1], v[0]]) / max(1, np.linalg.norm(v))
        thickness = abs((rail[2:].mean(0) - rail[0]) @ normal) / span
        return margin > 0.035 and thickness > 0.13, {
            "inset": round(float(margin), 3),
            "thickness": round(float(thickness), 3),
        }
    if "chair_back" in parts:
        back = parts["chair_back"]
        # Side profiles need a narrower neck where the back meets the seat.
        bottom = back[back[:, 1] > back[:, 1].max() - 1.5]
        ratio = np.ptp(bottom[:, 0]) / max(1, np.ptp(panel[:, 0]))
        return ratio < 0.65, {"junction_width": round(float(ratio), 3)}
    return True, {}


def verify(gray, items, first):
    """Remove rejected families, preserving prior objects and all parent indices."""
    kept = items.rows[:first]
    diagnostics = []
    indices = {}
    scale = items.size / gray.shape[1::-1]
    for index in range(first, len(items.rows)):
        part, q, trace = items.rows[index]
        if "parent" in part:
            parent = part["parent"]
            if parent >= first and parent not in indices:
                continue
            part = {**part, "parent": indices.get(parent, parent)}
        else:
            body = q / scale
            children = {
                p["role"]: poly / scale
                for p, poly, _ in items.rows[index + 1 :]
                if p.get("parent") == index
            }
            if part["role"] == "chair":
                accept, details = chair(body, children)
            elif "person_head" in children:
                accept, details = upper_body(
                    gray, body, children["person_head"], trace["head_test"]
                )
            else:
                accept, details = profile(gray, body)
            diagnostics.append(
                {
                    "role": part["role"],
                    "rule": trace["rule"],
                    "accepted": bool(accept),
                    **details,
                }
            )
            if not accept:
                continue
        indices[index] = len(kept)
        kept.append((part, q, trace))
    items.rows[:] = kept
    return diagnostics
