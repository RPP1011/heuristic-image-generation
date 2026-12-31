"""Deterministic, non-learned 2D pose retrieval diagnostic for COCO-17.

Supply coordinates normalized independently by each person's bounding-box
width and height. Both orientations use the same coordinate system. A score
measures image-plane pose similarity, not action identity or 3D articulation.
For a bank comparison, use equally sized candidate pools, exclude the source
photo, and report finite-match coverage alongside errors. Only compare errors
on paired queries having a finite match in both pools.
"""

import numpy as np

# COCO order starts with the nose, then eight left/right pairs from eyes to ankles.
_MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
# Together the five face landmarks carry one body landmark's weight.
_WEIGHT = np.array([0.2] * 5 + [1.0] * 12)


def flip_pose(pose):
    """Reflect x about 0.5 and swap semantic left/right pairs, including flags.

    Accept one (17, 3) array or batches of poses. Keep missing coordinate
    sentinels, e.g. COCO's (0, 0, 0), unchanged apart from the permutation.
    """
    pose = np.asarray(pose, dtype=float)
    if pose.shape[-2:] != (17, 3):
        raise ValueError("expected COCO poses with trailing shape (17, 3)")
    out = np.take(pose, _MIRROR, axis=-2)
    known = out[..., 2] > 0
    out[..., 0] = np.where(known, 1.0 - out[..., 0], out[..., 0])
    return out


def _valid(pose):
    return (pose[..., 2] > 0) & np.isfinite(pose).all(axis=-1)


def _score(query, bank):
    known = _valid(query)
    shared = known & _valid(bank)
    # A labeled but occluded joint (v=1) gets half weight, once per pair.
    visible = (query[:, 2] >= 2) & (bank[..., 2] >= 2)
    weights = shared * _WEIGHT * np.where(visible, 1.0, 0.5)
    delta = np.zeros_like(bank[..., :2])
    np.subtract(bank[..., :2], query[:, :2], where=shared[..., None], out=delta)
    error = np.minimum(0.5, np.hypot(delta[..., 0], delta[..., 1]))
    result = np.full(len(bank), np.inf)
    eligible = shared.sum(axis=1) >= 4
    if eligible.any():
        result[eligible] = (weights * error).sum(axis=1)[eligible] / weights.sum(
            axis=1
        )[eligible]
        evidence = known * _WEIGHT * np.where(query[:, 2] >= 2, 1.0, 0.5)
        missed = (~shared[eligible] * evidence).sum(axis=1) / evidence.sum()
        result[eligible] += 0.1 * missed
    return result


def pose_error(query, templates):
    """Return distances and flags indicating whether to reflect each template.

    Inputs have shapes (17, 3) and (N, 17, 3) in x, y, visibility order.
    Score = weighted mean Euclidean distance clipped per point at 0.5,
    plus 0.1 times the fraction of query evidence missing in the template.
    The latter discourages tiny overlaps and makes the score directional.
    A match needs four common annotated finite landmarks in one orientation.
    Unmatchable entries return (inf, False). Ties retain the direct pose.
    """
    query = np.asarray(query, dtype=float)
    bank = np.asarray(templates, dtype=float)
    if query.shape != (17, 3) or bank.ndim != 3 or bank.shape[1:] != (17, 3):
        raise ValueError("expected query (17, 3) and templates (N, 17, 3)")
    direct = _score(query, bank)
    reflected = _score(query, flip_pose(bank))
    flip = reflected + 1e-12 < direct
    return np.where(flip, reflected, direct), flip
