"""Use competing poses to verify individual heads and propose people in groups."""

from itertools import combinations

import cv2
import numpy as np

from . import profile_shape
from .object_shapes import (
    FORMS,
    NEIGHBOR_RULE,
    PROFILE_RULE,
    STANCE_RULE,
    duplicate_person,
    layer,
)
from .relative_shape import votes


def rim_strength(gray, x, y, d):
    """Does contrast continue around the chin in the same direction as the skull?"""
    alpha = np.arange(64) * np.pi / 32
    radius = np.linspace(0.26, 0.89, 18)[:, None] * d
    xx = (x + radius * np.sin(alpha)).astype("f")
    yy = (y - radius * np.cos(alpha) * 1.1).astype("f")
    patch = cv2.remap(
        gray.astype("f"), xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    delta = patch[4:] - patch[:-4]
    slopes = delta[np.argmax(abs(delta), axis=0), np.arange(64)]
    crown = np.r_[slopes[:23], slopes[-23:]]
    chin = slopes[25:40]
    return float(crown.mean() / (8 + crown.std()) * chin.mean() / (1 + chin.std()))


def directions(gray, x, y, d):
    return [
        profile_shape.directional_fit(gray, x, y, float(d), turns)[0]
        for turns in range(4)
    ]


def inspect(gray, x, y, d, has_legs):
    """A weak ambiguous pose needs additional support to keep its human label."""
    up, *others = directions(gray, x, y, d)
    alternate = max(others)
    best = max(
        up,
        *[
            profile_shape.directional_fit(gray, x, y, float(d * f))[0]
            for f in (0.83, 1.2)
        ],
    )
    relative = float(votes(gray, x, y, d).sum())
    ring = rim_strength(gray, x, y, d)
    weak = alternate > up and best < 3.8 and (relative < 0 or (not has_legs and d < 32))
    closed = ring > 16 and (alternate >= 4 or alternate > up - 0.5) and relative < 0
    return {
        "upright": round(up, 4),
        "other": round(alternate, 4),
        "rim": round(ring, 4),
        "reject": "closed rim" if closed else "competing direction" if weak else None,
        "anchor": not (closed or weak) and up - alternate > 0.25 and best > 3.6,
    }


def neighbors(x, y, d, anchors):
    """Check head sizes and vertical positions, allowing some perspective."""
    for a, b, r in anchors:
        dx, dy = abs(x - a), abs(y - b)
        if not (0.48 < d / r < 1.85 and dx < 14 * r and dy < 3.25 * r):
            continue
        scale = np.sqrt(d * r)
        distance = (np.hypot(dy, 3 * (d - r)) + 0.055 * dx) / scale
        if distance <= 2:
            yield distance


def additional(gray, anchors, old, *, unanchored=(), independent=False):
    """Every additional figure must stand on its own local image evidence."""
    a, b = profile_shape.tables()
    weights = b + 0.35 * a
    peaks = unanchored or profile_shape.candidates(
        gray, weights, minimum=2.9, limit=None
    )
    for raw, x, y, d, patch in peaks:
        if any(np.hypot(x - u, y - v) < 0.82 * max(d, r) for u, v, r in old):
            continue
        near = 0.0 if unanchored else min(neighbors(x, y, d, anchors), default=None)
        if near is None:
            continue
        shoulder_vote = float((patch[7:] * weights[7:]).sum())
        if independent and (shoulder_vote <= 0.76 or y <= d * 0.53):
            continue
        if independent and not 1.4 < (len(gray) - y) / d < 11.5:
            continue
        if shoulder_vote < 0.7:
            continue
        relative = float(votes(gray, x, y, d).sum())
        if independent and raw + 0.18 * relative < 3.9:
            continue
        if raw + 0.18 * relative < (3.62 if unanchored else 3.47):
            continue
        strengths, aligned = profile_shape.align(gray, x, y, d)
        shapes, shoulders, sides, support, standing = profile_shape.fit_body(
            gray, x, y, d
        )
        if independent and shoulders <= 0.18:
            continue
        if shoulders <= 0.12:
            continue
        # Both flanks need some independent support. Reward agreement across
        # scales and penalize displacement relative to a nearby strong head.
        agreement = (
            0.5 * (raw + np.mean(strengths))
            + 0.12 * relative
            + 0.06 * aligned
            + 0.16 * shoulders
            + 0.2 * sides.sum()
        )
        balance = (
            0.35 * (sides.min() - 0.5)
            + 0.25 * (shoulder_vote - 1)
            + 0.3 * (sides.max() - 0.75)
        )
        score = agreement + balance - 0.3 * near + 0.15 * np.log(d / 10)
        if score < (3.75 if unanchored else 3.95):
            continue
        if independent:
            if not single_support(score, standing, support, (len(gray) - y) / d):
                continue
            if rim_strength(gray, x, y, d) >= 4:
                continue
        up, *others = directions(gray, x, y, d)
        if up - max(others) <= (0.45 if unanchored else 0.30):
            continue
        yield (
            float(score),
            shapes,
            {
                **(
                    {
                        "stance_support": round(float(support), 4),
                        "has_stance": bool(standing),
                        "frame_cut": bool((len(gray) - y) / d < 4.6),
                    }
                    if independent
                    else {"peer_distance": round(float(near), 4)}
                ),
                "flank_support": sides.round(4).tolist(),
                "scale_votes": np.round(strengths, 4).tolist(),
                "orientation_gap": round(up - max(others), 4),
            },
        )


def single_support(score, standing, support, distance):
    """A weaker stance needs a stronger profile and a plausible ground distance."""
    if standing or distance < 4.6:
        return score >= 4.8
    return support > 0.16 and distance < 9 and score >= 5.0


def unassisted(gray, peaks):
    """Look for mutually supported people first, then verify isolated peaks."""
    pairs = list(paired(gray, peaks[:5]))
    if pairs:
        yield from pairs
    elif peaks:
        yield from additional(gray, [], [], unanchored=peaks, independent=True)


def paired(gray, peaks):
    """Without an existing head, require two distinct, mutually supported poses."""
    a, b = profile_shape.tables()
    weights = b + 0.35 * a
    options = [p for p in peaks if p[0] > 3.45 and (p[4][7:] * weights[7:]).sum() > 0.7]
    linked = []
    for j, (_, x, y, d, _) in enumerate(options):
        others = [p[1:4] for k, p in enumerate(options) if k != j]
        if min(neighbors(x, y, d, others), default=99) <= 1.6:
            linked.append(options[j])
    if len(linked) < 2:
        return
    fits = []
    for score, shapes, info in additional(gray, [], [], unanchored=linked):
        q = shapes[1][1]
        x, y = q[[0, 6]].mean(0)
        d = np.ptp(q[:, 0]) / 1.02
        if d < 3 or (len(gray) - y) > 13 * d:
            continue
        if inspect(gray, x, y, d, len(shapes) > 2)["reject"]:
            continue
        fits.append((x, y, d, score, shapes, info))
    selected = {}
    for j, k in combinations(range(len(fits)), 2):
        left, right = fits[j], fits[k]
        x, y, d = left[:3]
        u, v, r = right[:3]
        if abs(x - u) < 1.15 * np.sqrt(d * r):
            continue
        dist = min(neighbors(x, y, d, [(u, v, r)]), default=99.0)
        if dist > 1.6 or max(z[5]["orientation_gap"] for z in (left, right)) < 0.8:
            continue
        if all(len(z[4]) == 2 and z[1] + 4.6 * z[2] < len(gray) for z in (left, right)):
            continue
        joint = (left[3] + right[3]) * 0.5 - 0.3 * dist
        if joint <= 4.35:
            continue
        for n in [j, k]:
            if n not in selected or selected[n][0] < joint:
                selected[n] = (joint, dist)
    for k, (joint, dist) in selected.items():
        _, _, _, score, shapes, info = fits[k]
        yield (
            score,
            shapes,
            {
                **info,
                "peer_distance": round(float(dist), 4),
                "joint_score": round(float(joint), 4),
            },
        )


def reconsider(native, items, *, peaks=()):
    """Recheck the admitted heads once. Newly found people cannot seed a search."""
    report = {"rejected": [], "anchors": 0, "added": 0}
    heads = [
        (p["parent"], q, t["rule"])
        for p, q, t in items.rows
        if p.get("role") == "person_head" and "parent" in p
    ]
    if not heads and not peaks:
        return report
    ratio = 160 / max(native.shape)
    gray = cv2.resize(
        native,
        None,
        fx=ratio,
        fy=ratio,
        interpolation=cv2.INTER_AREA if ratio <= 1 else cv2.INTER_LINEAR,
    )
    scale = items.size / gray.shape[1::-1]
    anchors = []
    old = []
    legs = {p.get("parent") for p, _, _ in items.rows if p.get("role") == "leg"}
    for parent, poly, rule in heads:
        q = np.round(np.asarray(poly) / scale, 3)
        x, y = (q.min(0) + q.max(0)) * 0.5
        d = np.ptp(q[:, 0]) / (1.02 if rule == PROFILE_RULE else 1)
        if d < 2:
            continue
        old.append((x, y, d))
        test = inspect(gray, x, y, d, parent in legs)
        if test["reject"]:
            report["rejected"].append({"root": parent, **test})
        if test["anchor"]:
            anchors.append((x, y, d))
    report["anchors"] = len(anchors)
    if report["rejected"]:
        items.rows = layer(items.rows, [v["root"] for v in report["rejected"]])
    if heads and not anchors:
        return report
    candidates = additional(gray, anchors, old) if heads else unassisted(gray, peaks)
    for score, shapes, info in sorted(candidates, key=lambda r: -r[0]):
        if len(items.rows) + len(shapes) > 96 or duplicate_person(
            items.rows, shapes[1][1] * scale
        ):
            continue
        rule = STANCE_RULE if "has_stance" in info else NEIGHBOR_RULE
        role, q = shapes[0]
        root = items.add(
            role,
            FORMS[role],
            q * scale,
            rule,
            fit=round(score, 5),
            uncertain=True,
            **info,
        )
        if root is None:
            continue
        for role, q in shapes[1:]:
            items.add(role, FORMS[role], q * scale, rule, root, uncertain=True)
        report["added"] += 1
    if report["added"]:
        items.rows = layer(items.rows)
    return report
