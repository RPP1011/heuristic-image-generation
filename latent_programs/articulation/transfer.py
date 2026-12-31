"""Retarget projected limb directions from a caller-selected COCO-17 pose bank.

All distances are in each actor's own pixel coordinates. The torso gives a
local vertical, so donor translation, scale and in-plane rotation do not have
to match. The caller is responsible for disjoint source and donor photos.
"""

import itertools

import numpy as np

# Proximal edges first, followed by their children in the same order.
_ROOTS = np.array([5, 6, 11, 12])
_MIDS = np.array([7, 8, 13, 14])
_TIPS = np.array([9, 10, 15, 16])
_START = np.r_[_ROOTS, _MIDS]
_END = np.r_[_MIDS, _TIPS]
_FLIP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])
_LIMIT = np.deg2rad([32, 32, 26, 26, 46, 46, 36, 36])


def _read(pose):
    x = np.asarray(pose, float)
    if x.shape != (17, 3):
        raise ValueError("expected COCO joints with shape (17, 3)")
    return x


def _describe(p):
    valid = (p[:, 2] > 0) & np.isfinite(p).all(1)
    xy = np.where(valid[:, None], p[:, :2], 0.0)
    sides = valid[5:7] & valid[11:13]
    if not sides.any():
        return None
    down = (xy[11:13] - xy[5:7])[sides].mean(0)
    scale = np.linalg.norm(down)
    if scale < 1e-6:
        return None
    v = xy[_END] - xy[_START]
    length = np.linalg.norm(v, axis=1) / scale
    use = valid[_START] & valid[_END] & (length > 0.06) & (length < 2)
    # Require an anchor and an elbow/knee for every moving distal joint.
    use[4:] &= use[:4]
    if not use.any():
        return None
    directions = np.arctan2(v[:, 1], v[:, 0]) - np.arctan2(down[1], down[0])
    return xy, valid, scale, length, use, directions


def _conflicts(x, valid, scale):
    """Detect edge crossings, near-coincident landmarks and joints inside the torso."""
    a, b = np.r_[_START, 5, 11, 5, 6], np.r_[_END, 6, 12, 11, 12]

    def side(i, j, k):
        u = x[j] - x[i]
        v = x[k] - x[i]
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    i, j = np.triu_indices(len(a), 1)
    usable = valid[a] & valid[b]
    crosses = usable[i] & usable[j]
    for u, v in ((i, j), (j, i)):
        crosses &= (a[u] != a[v]) & (b[u] != b[v]) & (a[u] != b[v])
        crosses &= side(a[u], b[u], a[v]) * side(a[u], b[u], b[v]) < 0
    distances = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    close = valid[:, None] & valid[None, :] & (distances < 0.06 * scale)
    # A limb can enter the torso from a shared shoulder/hip without crossing
    # any edge. Test against all four sides when the torso is fully observed.
    interior = np.zeros(8, dtype=bool)
    if valid[_ROOTS].all():
        perimeter = [5, 6, 12, 11, 5]
        sides = np.stack([side(u, v, _END) for u, v in itertools.pairwise(perimeter)])
        interior = valid[_END] & ((sides > 0).all(0) | (sides < 0).all(0))
    return np.r_[crosses, close.ravel(), interior]


def _rotate(x, delta):
    v = x[_END] - x[_START]
    d = v * np.cos(delta[:, None]) + v[:, ::-1] * [-1, 1] * np.sin(delta[:, None])
    out = x.copy()
    moved = np.abs(delta) > 1e-10
    out[_MIDS[moved[:4]]] = (x[_ROOTS] + d[:4])[moved[:4]]
    tips = moved[:4] | moved[4:]
    out[_TIPS[tips]] = (out[_MIDS] + d[4:])[tips]
    return out


def transfer(source, candidates):
    """Return (new pose, JSON-safe trace). Abstain on missing or unsafe matches.

    No pixel bounds are inferred from landmarks. The renderer must allocate a
    canvas for moved limbs. A missing donor wrist/ankle follows the rotation
    of its proximal bone when both source segments are usable.
    """
    p = _read(source)
    trace = {
        "target": None,
        "mirrored": False,
        "motion": 0.0,
        "amount": 0.0,
        "segments": [],
        "reason": "no compatible pose",
    }
    desc = _describe(p)
    if desc is None:
        trace["reason"] = "missing torso or usable limb"
        return p.copy(), trace
    x, valid, scale, length, use, directions = desc
    forbidden = _conflicts(x, valid, scale)
    proposals = []
    for key in sorted(candidates):
        donor = _read(candidates[key])
        reflected = donor[_FLIP].copy()
        reflected[:, 0] *= -1
        choices = []
        for mirrored, q in enumerate((donor, reflected)):
            ref = _describe(q)
            if ref is None:
                continue
            _, _, _, lengths, usable, angles = ref
            shared = use & usable
            if not shared.any():
                continue
            angle = angles - directions
            delta = np.arctan2(np.sin(angle), np.cos(angle))
            diff = abs(delta[shared])
            # Exclude the same pose even when supplied at another scale or reflection.
            if np.all(shared == use) and diff.max() < 1e-5:
                choices = []
                break
            if diff.max() < np.deg2rad(5):
                continue
            size = np.mean(abs(np.log(lengths[shared] / length[shared])))
            missing = 1 - shared.sum() / use.sum()
            direct = shared & (p[_END, 2] >= 2) & (q[_END, 2] >= 2)
            occluded = 1 - direct.sum() / shared.sum()
            # Prefer similar view and pose, penalizing missing or occluded joints.
            cost = np.mean(diff) + 0.4 * size + 1.2 * missing + 0.2 * occluded
            turn = np.where(shared, np.clip(delta, -_LIMIT, _LIMIT), 0.0)
            # If a known source tip is too foreshortened, lock its entire chain.
            turn[:4][valid[_TIPS] & ~use[4:]] = 0
            follow = use[4:] & ~shared[4:]
            turn[4:][follow] = turn[:4][follow]
            choices.append((float(cost), bool(mirrored), str(key), turn))
        proposals.extend(choices)
    for cost, mirror, key, turn in sorted(proposals, key=lambda r: r[:3]):
        for amount in (0.85, 0.6, 0.4, 0.25):
            delta = turn * amount
            out = _rotate(x, delta)
            out[~valid] = x[~valid]
            motion = np.linalg.norm(out - x, axis=1).max()
            if motion < 0.08 * scale:
                break
            if motion > 0.58 * scale:
                continue
            if (_conflicts(out, valid, scale) & ~forbidden).any():
                continue
            # Do not create a newly doubled-back elbow or knee.
            bend = np.cos(directions[:4] - directions[4:])
            projected = directions + delta
            bent = np.cos(projected[:4] - projected[4:])
            if (use[4:] & (bent < -0.90) & (bent < bend - 1e-6)).any():
                continue
            result = p.copy()
            result[valid, :2] = out[valid]
            segments = [
                {"from": int(a), "to": int(b), "degrees": float(np.degrees(r))}
                for a, b, r in zip(_START, _END, delta)
                if abs(r) > 1e-10
            ]
            trace.update(
                target=key,
                mirrored=mirror,
                amount=amount,
                motion=float(motion),
                score=cost,
                segments=segments,
                reason="transferred",
            )
            return result, trace
    return p.copy(), trace
