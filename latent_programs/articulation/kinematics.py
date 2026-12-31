"""Planar forward and inverse kinematics for one COCO-17 actor.

Coordinates are (x right, y down, visibility) in the actor's native pixels.
Use the same unit on both axes. Coordinates may extend outside the crop.
All edits return independent floating-point copies and preserve visibility.
"""

import numpy as np

# Shoulder, elbow, wrist and hip, knee, ankle. Anatomical left precedes right.
LIMBS = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16))


def valid(pose):
    """Mask known joints, including COCO's labeled but occluded points (v=1)."""
    p = np.asarray(pose, dtype=float)
    if p.shape != (17, 3):
        raise ValueError("expected one COCO pose of shape (17, 3)")
    return np.isfinite(p).all(axis=1) & (p[:, 2] > 0)


def rotate(pose, joint_index, degrees):
    """Rotate a limb by degrees clockwise around a fixed shoulder, hip, elbow or knee.

    A proximal pivot moves both downstream landmarks as a rigid unit. Missing
    descendants stay untouched. A missing pivot makes the edit a no-op.
    """
    out = np.array(pose, dtype=float, copy=True)
    mask = valid(out)
    limb = next((c for c in LIMBS if joint_index in c[:2]), None)
    if limb is None:
        raise ValueError("pivot must be a shoulder, elbow, hip or knee")
    if not np.isscalar(degrees) or not np.isfinite(degrees):
        raise ValueError("expected a finite rotation in degrees")
    pivot = limb.index(joint_index)
    if not mask[limb[pivot]]:
        return out
    downstream = [i for i in limb[pivot + 1 :] if mask[i]]
    origin = out[limb[pivot], :2]
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    out[downstream, :2] = (out[downstream, :2] - origin) @ [[c, s], [-s, c]] + origin
    return out


def _side(direction, upper):
    return direction[0] * upper[1] - direction[1] * upper[0]


def solve(pose, tip_index, xy, bend=None):
    """Move a wrist or ankle to xy, keeping the root and both lengths fixed.

    Clamp the root-to-tip distance to [abs(a-b), a+b]. A target at the root
    uses the old tip direction. With equal lengths the limb folds in place.
    bend=+1 places the middle joint clockwise of the root-to-target ray
    (below it for a rightward ray), -1 counterclockwise. None preserves the
    old bend. For a straight limb prefer the nearer solution, breaking exact
    ties symmetrically for left and right. Incomplete or zero-length chains
    are returned unchanged. No 3D joint limits or collision checks are applied.
    """
    out = np.array(pose, dtype=float, copy=True)
    mask = valid(out)
    limb = next((c for c in LIMBS if tip_index == c[2]), None)
    if limb is None:
        raise ValueError("tip must be a wrist or ankle")
    if bend not in (None, -1, 1):
        raise ValueError("bend must be -1, 1 or None")
    target = np.asarray(xy, dtype=float)
    if target.shape != (2,) or not np.isfinite(target).all():
        raise ValueError("expected finite target (x, y)")
    if not mask[list(limb)].all():
        return out
    root, middle, tip = limb
    origin = out[root, :2]
    upper = out[middle, :2] - origin
    lower = out[tip, :2] - out[middle, :2]
    a, b = np.hypot(*upper), np.hypot(*lower)
    if min(a, b) == 0:
        return out

    old = out[tip, :2] - origin
    delta = target - origin
    distance = np.hypot(*delta)
    reach = np.clip(distance, abs(a - b), a + b)
    if reach == 0:
        out[tip, :2] = origin
        return out
    direction = delta / distance if distance else old / np.hypot(*old)
    normal = np.array([-direction[1], direction[0]])
    if bend is None:
        side = _side(old, upper)
        if abs(side) <= 1e-12 * a * b:
            side = _side(direction, upper)
        bend = np.sign(side) or (-1 if root % 2 else 1)

    # Intersect circles about the root and clamped tip. Factor a²-b² to
    # avoid cancellation when the two bone lengths are nearly equal.
    along = 0.5 * (reach + (a - b) * (a + b) / reach)
    height = np.sqrt(max(0.0, (a - along) * (a + along)))
    if reach in (a + b, abs(a - b)):
        height = 0.0
    out[middle, :2] = origin + along * direction + bend * height * normal
    out[tip, :2] = origin + reach * direction
    return out
