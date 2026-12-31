"""Persist a selection by reconstructing the source split before re-encoding."""

import numpy as np
from scipy.spatial import cKDTree

from .address import address
from .local import extract_groups
from .observe import raster
from .part_transfer import transfer
from .partition import partition
from .pose_transfer import boundaries
from .range_program import decode, encode, mass
from .range_words import canonical, pack, unpack
from .register import align
from .rotate_data import shell
from .rotor import pack_rotation, unpack_rotation


def refresh(model, source, observed):
    """Assign observed cell centers first. Empty regions retain their last record."""
    records, _ = unpack(source)
    labels, splits = address(records, observed)
    if not len(labels):
        raise ValueError("expected observed cell centers")
    counts = np.bincount(labels, minlength=5)
    cells = raster(observed)
    # Only nonempty groups enter the feature extractor.
    active, dense = np.unique(labels, return_inverse=True)
    _, features = extract_groups(observed, dense, len(active))
    scores = features @ model.bank.T
    best = scores.argmax(1)
    for j, piece in enumerate(active):
        box = cells[labels == piece]
        records[piece] = np.r_[box.min(0), box.max(0), best[j]]
    costs = [
        float(np.abs(mass(records, m) - counts / len(labels)).sum()) for m in (0, 1)
    ]
    raw = pack(records, int(np.argmin(costs)))
    order = canonical(records)
    return (
        raw,
        order,
        {
            "cuts": splits,
            "counts": counts.tolist(),
            "mass_errors": costs,
            "active": active.tolist(),
            "best": best.tolist(),
            "confidence": scores.max(1).tolist(),
            "old_to_new": np.argsort(order).tolist(),
        },
    )


def closest_box(records, xyz):
    lo = records[:, :3] / 16 - 1
    hi = (records[:, 3:6] + 1) / 16 - 1
    delta = np.maximum(np.maximum(lo - xyz[:, None], xyz[:, None] - hi), 0)
    return np.sum(delta**2, axis=2).argmin(1)


def alternatives(model, raw, fresh):
    """Only source and target codes enter the independent-decomposition controls."""
    src, ids = decode(model, raw)
    xyz, groups = decode(model, fresh)
    records, _ = unpack(raw)
    outputs = {"replay": (src, ids)}
    matches = {}
    for name in ("centers", "shape"):
        result = transfer(src, ids, xyz, groups, simple=name == "centers")
        matches[name] = result
        outputs[name] = (xyz, np.argsort(result["match"])[groups])
    outputs["nearest"] = (xyz, ids[cKDTree(src).query(xyz)[1]])
    outputs["box"] = (xyz, closest_box(records, xyz))
    outputs["planes"] = (xyz, address(records, xyz)[0])
    bands = partition(src)
    outputs["height"] = (xyz, np.searchsorted(boundaries(src, bands), xyz[:, 1]))
    return outputs, bands, matches


def observe(model, a, b):
    """Estimate pose on transient observations, then save the two alternative codes."""
    rotations, quality = align(a, b)
    packed = pack_rotation(rotations["refine"])
    pose = unpack_rotation(packed)
    aligned = shell(b @ pose.T)
    raw, _ = encode(model, a)
    fresh, _ = encode(model, aligned)
    updated, order, trace = refresh(model, raw, aligned)
    outputs, bands, matches = alternatives(model, raw, fresh)
    xyz, ids = decode(model, updated)
    outputs["refresh"] = (xyz, order[ids])
    return (
        outputs,
        bands,
        pose,
        {
            "source": raw.hex(),
            "fresh": fresh.hex(),
            "refresh": updated.hex(),
            "pose": packed.hex(),
            "error": quality["refine_error"],
            "gap": quality["relative_gap"],
            "matches": matches,
            "update": trace,
        },
    )
