"""Edit a local object around inferred contacts, then share the camera renderer."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import part_words, range_program, range_words
from .render import ANGLES, view
from .rotor import pack_rotation, unpack_rotation
from .selection import selected, transport


def connections(xyz, ids):
    """Build a rooted minimum spanning tree using closest sampled surfaces."""
    clouds = [xyz[ids == j] for j in range(5)]
    trees = [cKDTree(c) for c in clouds]
    root = int(np.bincount(ids).argmax())
    edges = {}
    for i in range(5):
        for j in range(i):
            distance, nearest = trees[j].query(clouds[i])
            keep = np.argsort(distance, kind="stable")[: min(8, len(distance))]
            pivot = (clouds[i][keep] + clouds[j][nearest[keep]]).mean(0) / 2
            edges[i, j] = edges[j, i] = (
                float(distance[keep].mean()),
                np.round(pivot * 256) / 256,
            )
    seated = {root}
    links = []
    while len(seated) < 5:
        cost, a, b = min(
            (edges[i, j][0], i, j) for i in seated for j in range(5) if j not in seated
        )
        links.append(
            {"parent": a, "child": b, "gap": cost, "pivot": edges[a, b][1].tolist()}
        )
        seated.add(b)
    return root, links


def articulate(xyz, ids, piece, spin=None, branch=False):
    root, links = connections(xyz, ids)
    active = set()
    if piece is not None:
        if piece not in range(5):
            raise ValueError("expected a piece in 0..4")
        active.add(piece)
    if branch:
        if piece is None:
            raise ValueError("a branch requires a selected piece")
        for e in links:
            if e["parent"] in active:
                active.add(e["child"])
    mask = np.isin(ids, list(active))
    result = xyz.copy()
    pose = None
    if spin is not None:
        if not active:
            raise ValueError("a spin requires a selected piece")
        pivot = (
            np.zeros(3)
            if root == piece
            else np.array(next(e["pivot"] for e in links if e["child"] == piece))
        )
        raw = pack_rotation(
            Rotation.from_euler("xyz", spin, degrees=True).as_matrix().T
        )
        result[mask] = (result[mask] - pivot) @ unpack_rotation(raw) + pivot
        if (np.abs(result) > 1).any():
            raise ValueError("the rotated piece would leave the canonical cube")
        pose = {"degrees": list(spin), "hex": raw.hex(), "pivot": pivot.tolist()}
    return (
        result,
        mask,
        {"root": root, "links": links, "selected": sorted(active), "spin": pose},
    )


def revise(model, raw, exact, updates):
    if exact:
        records, mode = range_words.unpack(raw)
    else:
        records, mode = part_words.unpack(raw), None
    changes = []
    for update in updates:
        part, shape = map(int, update.split("="))
        if part not in range(5) or shape not in range(64):
            raise ValueError("expected part 0..4 and prototype 0..63")
        changes.append([part, int(records[part, -1]), shape])
        records[part, -1] = shape
    if exact:
        after = range_words.pack(records, mode)
        xyz, ids = range_program.decode(model, after)
        perm = range_words.canonical(records)
        ids = perm[ids]
    else:
        after = part_words.pack(records)
        xyz, ids = model.decode(records)
        perm = np.arange(5)
    return (
        xyz,
        ids,
        {
            "before": raw.hex(),
            "after": after.hex(),
            "records_in_input_order": records.tolist(),
            "updates": changes,
            "mode": mode,
            "old_to_new": np.argsort(perm).tolist(),
            "points_per_part": np.bincount(ids).tolist(),
        },
    )


def render_parts(
    model,
    raw,
    exact,
    updates,
    piece,
    spin=None,
    branch=False,
    shift=None,
    rotation=None,
    pieces=None,
):
    from .replay import intervene

    xyz, ids, trace = revise(model, raw, exact, updates)
    if pieces is not None and (spin is not None or branch or piece is not None):
        raise ValueError("use a single --piece for contact edits")
    xyz, mask, structure = articulate(xyz, ids, piece, spin, branch)
    if pieces is not None:
        if len(pieces) != 5 or set(pieces) - {"0", "1"}:
            raise ValueError("expected five binary digits, with part 0 at right")
        word = int(pieces, 2)
        mask = selected(ids, word)
        structure["selected"] = np.unique(ids[mask]).tolist()
        trace.update(
            input_mask=pieces, output_mask=f"{transport(word, trace['old_to_new']):05b}"
        )
    xyz = intervene(xyz, mask, shift)
    if rotation is not None:
        xyz = xyz @ unpack_rotation(bytes.fromhex(rotation))
    trace.update(
        structure=structure,
        angles=ANGLES,
        selected_points=int(mask.sum()),
        piece=piece,
        shift_steps=shift,
        rotation=rotation,
    )
    return np.hstack([view(xyz, j, mask)[0] for j in range(len(ANGLES))]), trace
