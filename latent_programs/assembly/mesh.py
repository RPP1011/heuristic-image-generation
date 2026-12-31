"""Decode exact-range programs directly to editable triangle meshes or a fused skin."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes

from .local import FILE, SIDE, Local, order
from .part_edit import articulate
from .part_words import HALF_EXTENTS
from .range_program import decode, frame
from .range_words import unpack
from .rotor import unpack_rotation

LEVEL = 0.2
BLUR = 0.52
DEFAULT = "4d2de1012a5b1f03e1ec37045ebb435b1554dca5"
BLUE = [53, 123, 162, 255]
ORANGE = [232, 111, 49, 255]


def field(model, record, sub):
    """Evaluate smoothed squared weights on a subvoxel lattice in world axis order."""
    width = record[3:6] - record[:3] + 1
    _, half = frame(record)
    levels = np.abs(half[:, None] - HALF_EXTENTS).argmin(1)
    perm = order(np.r_[np.zeros(3), levels])
    density = (
        model.bank[record[-1]].reshape((SIDE,) * 3).transpose(np.argsort(perm)) ** 2
    )
    smooth = gaussian_filter(density, BLUR * SIDE / width, mode="reflect")
    axes = [(np.arange(n) + 0.5) * SIDE / n - 0.5 for n in width * sub]
    samples = map_coordinates(
        smooth, np.meshgrid(*axes, indexing="ij"), order=1, mode="nearest"
    )
    # Clamp high values so interpolation against outside zero stops at the box face.
    return np.minimum(2 * LEVEL, samples / samples.max())


def skin(grid, origin, sub):
    """Pad the field by empty space to close surfaces touching the volume boundary."""
    v, f, _, _ = marching_cubes(np.pad(grid, 1), level=LEVEL, allow_degenerate=False)
    points = (v.astype(float) - 0.5) / (16 * sub) + origin / 16 - 1
    mesh = trimesh.Trimesh(points, f, process=False)
    # Marching cubes orients towards high values. Flip globally to preserve cavities.
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_volume:
        raise ValueError("non-watertight or inconsistent triangle winding")
    return mesh


def describe(mesh):
    return {
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "closed": bool(mesh.is_watertight),
        "winding": bool(mesh.is_winding_consistent),
        "components": int(mesh.body_count),
        "volume": float(mesh.volume),
    }


def fused_skin(records, fields, sub):
    volume = np.zeros((32 * sub,) * 3, dtype="f")
    for r, samples in zip(records, fields, strict=True):
        start = r[:3] * sub
        bounds = tuple(
            slice(a, a + n) for a, n in zip(start, samples.shape, strict=True)
        )
        volume[bounds] = np.maximum(volume[bounds], samples)
    return skin(volume, np.zeros(3), sub)


def build(model, raw, sub=4, piece=None, spin=None):
    if sub not in (2, 4, 6, 8):
        raise ValueError("subdivision must be 2, 4, 6 or 8")
    records, _ = unpack(raw)
    cloud, ids = decode(model, raw)
    _, _, structure = articulate(cloud, ids, piece, spin)
    pivots = {e["child"]: np.array(e["pivot"]) for e in structure["links"]}
    pivots[structure["root"]] = np.zeros(3)
    fields = []
    scene = trimesh.Scene()
    parts = []
    for i, r in enumerate(records):
        samples = field(model, r, sub)
        fields.append(samples)
        m = skin(samples, r[:3], sub)
        pivot = pivots[i]
        m.apply_translation(-pivot)
        transform = np.eye(4)
        transform[:3, 3] = pivot
        if piece == i and spin is not None:
            transform[:3, :3] = unpack_rotation(
                bytes.fromhex(structure["spin"]["hex"])
            ).T
        name = f"part_{i}_shape_{r[6]:02d}"
        color = ORANGE if i == piece else BLUE
        m.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name="selected" if piece == i else "base",
                baseColorFactor=color,
                roughnessFactor=0.63,
                metallicFactor=0.02,
            )
        )
        scene.add_geometry(m, node_name=name, geom_name=name, transform=transform)
        parts.append(
            {"name": name, "record": r.tolist(), "pivot": pivot.tolist(), **describe(m)}
        )
    # A posed set of independent rigid bodies has no guaranteed union.
    fused = fused_skin(records, fields, sub) if spin is None else None
    return (
        scene,
        fused,
        {
            "program": raw.hex(),
            "subdivisions": sub,
            "threshold": LEVEL,
            "blur_cells": BLUR,
            "parts": parts,
            "structure": structure,
            "fused": describe(fused) if fused is not None else None,
        },
    )


def save(model, raw, stem, sub=4, piece=None, spin=None):
    stem = Path(stem)
    stem.parent.mkdir(exist_ok=True, parents=True)
    scene, fused, trace = build(model, raw, sub, piece, spin)
    files = {}

    def write(ext, blob):
        path = stem.with_suffix(ext)
        path.write_bytes(blob)
        files[path.name] = hashlib.sha256(blob).hexdigest()

    write(".glb", scene.export(file_type="glb", include_normals=True))
    if fused is not None:
        write(
            ".obj",
            fused.export(file_type="obj", include_normals=True, digits=10).encode(),
        )
    trace["files"] = files
    stem.with_suffix(".json").write_text(
        json.dumps(trace, indent=2, allow_nan=False) + "\n"
    )
    return trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranges", default=DEFAULT, help="20-byte program, in hex")
    p.add_argument("--sub", type=int, choices=[2, 4, 6, 8], default=4)
    p.add_argument("--piece", type=int, choices=range(5))
    p.add_argument("--spin", type=int, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--out", type=Path, default=Path("cache/assembly/mesh/table"))
    args = p.parse_args()
    with np.load(FILE) as w:
        model = Local(w)
    trace = save(
        model, bytes.fromhex(args.ranges), args.out, args.sub, args.piece, args.spin
    )
    print(trace["files"], trace["fused"])


if __name__ == "__main__":
    main()
