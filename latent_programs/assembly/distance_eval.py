"""Test geometry, held-out images and a single persistent edit from a frozen code."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from . import mesh, triangles
from .bench import cohort, shape
from .distance import Distances
from .fetch import ROOT
from .level_sets import pieces
from .local import FILE, Local
from .local_study import compare
from .partition import partition
from .range_program import decode, encode
from .range_study import halves, overlap, rendered
from .range_words import unpack
from .rotate_data import shell
from .selection import expand, selected

REPORT = Path("run/assembly_surface.json")
METHODS = ("old", "half", "band", "boxes", "constant", "repair")
SUB = 3


def candidate(model, d, records, method):
    if method == "boxes":
        fields = [np.full((r[3:6] - r[:3] + 1) * SUB, 0.4, dtype="f") for r in records]
        trace = {}
    else:
        fields, trace = pieces(model, d, records, SUB, method)
    fused = mesh.fused_skin(records, fields, SUB)
    parts = [mesh.skin(f, r[:3], SUB) for r, f in zip(records, fields, strict=True)]
    return fused, parts, trace


def edited(parts, word, dx):
    vertices = []
    faces = []
    masks = []
    n = 0
    for i, part in enumerate(parts):
        active = bool(word & (1 << i))
        v = np.asarray(part.vertices).copy()
        if active:
            v[:, 0] += dx
        vertices.append(v)
        faces.append(part.faces + n)
        masks.append(np.full(len(part.faces), active))
        n += len(v)
    return np.vstack(vertices), np.vstack(faces), np.concatenate(masks)


def draw(parts, word, dx):
    v, f, sel = edited(parts, word, dx)
    views = [triangles.view(v, f, j, sel) for j in range(3)]
    rgb = np.stack([im for im, _ in views])
    masks = np.stack([fg for _, fg in views])
    return rgb, masks, masks & (rgb[..., 0] > rgb[..., 2])


def reference(p, labels):
    truth = labels == np.bincount(labels).argmax()
    region = p[truth]
    click = region[np.linalg.norm(region - region.mean(0), axis=1).argmin()]
    dx = 0.125 if click[0] < 0 else -0.125
    shifted = p.copy()
    shifted[truth, 0] += dx
    return click, dx, truth, shifted


def image_stats(original, ref, ref_moved, ref_paint, moved, paint):
    a, b, c = (
        overlap(original, ref),
        overlap(moved, ref_moved),
        overlap(paint, ref_paint),
    )
    return {
        "views": a,
        "shifted": b,
        "edit_views": c,
        "projection": float(np.mean(a)),
        "shift": float(np.mean(b)),
        "paint": float(np.mean(c)),
    }


def evaluate(job):
    i, p, dataset = job
    with np.load(FILE) as w:
        model = Local(w)
    d = Distances()
    a, b = halves(i)
    raw, _ = encode(model, shell(p[a]))
    records, _ = unpack(raw)
    xyz, ids = decode(model, raw)
    with h5py.File(ROOT / (dataset + "0.h5")) as f:
        labels = f["seg"][i][b]
    ref = p[b]
    click, dx, truth, shifted = reference(ref, labels)
    word = expand(ids, partition(xyz), cKDTree(xyz).query(click)[1])
    original = rendered(ref, truth)[0]
    target, orange = rendered(shifted, truth)
    mask = selected(ids, word)
    moved = xyz.copy()
    moved[mask, 0] += dx
    scores = {
        "points": {
            **shape(ref, xyz),
            **image_stats(
                rendered(xyz, mask)[0], original, target, orange, *rendered(moved, mask)
            ),
        }
    }
    fallbacks = []
    update = None
    for name in METHODS:
        try:
            fused, parts, trace = candidate(model, d, records, name)
        except ValueError as error:
            if name == "old":
                raise
            fallbacks.append([name, str(error)])
            fused, parts, trace = candidate(model, d, records, "old")
        if name == "repair":
            update = trace
        samples, _ = trimesh.sample.sample_surface(fused, 2048, seed=3923 + i)
        observed = rendered(samples, np.zeros(len(samples), bool))[0]
        _, fg, chosen = draw(parts, word, dx)
        groups = trimesh.graph.connected_component_labels(
            fused.edges, node_count=len(fused.vertices)
        )
        areas = np.bincount(groups[fused.faces[:, 0]], weights=fused.area_faces)
        scores[name] = {
            **shape(ref, samples),
            **image_stats(observed, original, target, orange, fg, chosen),
            "single": int(len(areas) == 1),
            "bodies": len(areas),
            "loose": float(1 - areas.max() / areas.sum()),
            "triangles": len(fused.faces),
        }
    return {
        "id": i,
        "program": raw.hex(),
        "command": word,
        "shift_steps": int(dx * 32),
        "fallbacks": fallbacks,
        "update": update,
        "scores": scores,
    }


def main(confirm):
    name = "test" if confirm else "val"
    subjects = cohort(name, 1536)[1408:] if confirm else cohort(name, 24)
    if confirm:
        seen = json.loads(Path("run/assembly_expand.json").read_text())["cases"]
        assert len(subjects) == 128 and min(i for i, _ in subjects) > max(
            r["id"] for r in seen
        )
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(evaluate, [(i, p, name) for i, p in subjects]):
            rows.append(r)
            if len(rows) % 8 == 0:
                print(len(rows), flush=True)
    stats = {}
    for k in [
        "distance",
        "f1",
        "single",
        "bodies",
        "loose",
        "projection",
        "shift",
        "paint",
    ]:
        values = {
            m: [r["scores"][m][k] for r in rows]
            for m, v in rows[0]["scores"].items()
            if k in v
        }
        stats[k] = compare(values, "repair")
        print(k, {m: round(v["mean"], 5) for m, v in stats[k].items()})
    path = REPORT if confirm else ROOT / "distance_val.json"
    path.write_text(
        json.dumps({"summary": stats, "cases": rows}, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true")
    main(parser.parse_args().confirm)
