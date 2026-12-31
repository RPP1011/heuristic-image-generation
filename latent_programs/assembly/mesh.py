"""Decode exact-range programs directly to editable triangle meshes or a fused skin."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes

from . import triangles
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


def density(model, record, sub):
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
    return samples / samples.max()


def field(model, record, sub):
    # Clamp high values so interpolation against outside zero stops at the box face.
    return np.minimum(2 * LEVEL, density(model, record, sub))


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


def build(
    model,
    raw,
    sub=4,
    piece=None,
    spin=None,
    *,
    method="old",
    mask=None,
    shift=None,
    rotation=None,
):
    """Build a shared scene for GLB and three rasterized views."""
    if sub not in (2, 3, 4, 6, 8):
        raise ValueError("subdivision must be 2, 3, 4, 6 or 8")
    records, _ = unpack(raw)
    cloud, ids = decode(model, raw)
    _, _, structure = articulate(cloud, ids, piece, spin)
    pivots = {e["child"]: np.array(e["pivot"]) for e in structure["links"]}
    pivots[structure["root"]] = np.zeros(3)
    if mask is not None:
        if (
            piece is not None
            or spin is not None
            or len(mask) != 5
            or set(mask) - {"0", "1"}
            or int(mask, 2) == 0
        ):
            raise ValueError("supply one nonempty five-bit mask or a single piece")
        structure["selected"] = [i for i in range(5) if (int(mask, 2) >> i) & 1]
    if shift is not None:
        steps = np.asarray(shift)
        if (
            not structure["selected"]
            or steps.shape != (3,)
            or steps.dtype.kind not in "iu"
            or np.any(steps > 31)
            or np.any(steps < -31)
        ):
            raise ValueError(
                "a shift needs a selection and 3 integer steps within -31..31"
            )
    pose = np.eye(4)
    if rotation is not None:
        pose[:3, :3] = unpack_rotation(bytes.fromhex(rotation)).T
    if method == "old":
        fields = [field(model, r, sub) for r in records]
        audit = {}
    else:
        from .distance import Distances
        from .level_sets import pieces

        regressor = (
            None if method in ("half", "band", "density_repair") else Distances()
        )
        fields, audit = pieces(model, regressor, records, sub, method)
    scene = trimesh.Scene()
    parts = []
    for i, r in enumerate(records):
        samples = fields[i]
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
        active = i in structure["selected"]
        if active and shift is not None:
            transform[:3, 3] += steps / 32
        transform = pose @ transform
        color = ORANGE if active else BLUE
        m.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name="selected" if active else "base",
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
    fused = fused_skin(records, fields, sub) if spin is None and shift is None else None
    if fused is not None and rotation is not None:
        fused.apply_transform(pose)
    return (
        scene,
        fused,
        {
            "program": raw.hex(),
            "subdivisions": sub,
            "threshold": LEVEL,
            "blur_cells": BLUR
            if method in ("old", "half", "band", "density_repair")
            else None,
            "surface": method,
            "field_trace": audit,
            "shift_steps": shift,
            "rotation": rotation,
            "parts": parts,
            "structure": structure,
            "fused": describe(fused) if fused is not None else None,
        },
    )


def pictures(scene, trace):
    points, faces, paint = [], [], []
    offset = 0
    for i, part in enumerate(trace["parts"]):
        matrix, key = scene.graph[part["name"]]
        m = scene.geometry[key]
        points.append(m.vertices @ matrix[:3, :3].T + matrix[:3, 3])
        faces.append(m.faces + offset)
        offset += len(m.vertices)
        paint.append(np.full(len(m.faces), i in trace["structure"]["selected"]))
    v, f, masks = np.vstack(points), np.vstack(faces), np.concatenate(paint)
    return np.hstack([triangles.view(v, f, j, masks)[0] for j in range(3)])


def save(model, raw, stem, sub=4, piece=None, spin=None, **kwargs):
    stem = Path(stem)
    stem.parent.mkdir(exist_ok=True, parents=True)
    scene, fused, trace = build(model, raw, sub, piece, spin, **kwargs)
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
    buf = io.BytesIO()
    Image.fromarray(pictures(scene, trace)).save(buf, format="PNG")
    write(".views.png", buf.getvalue())
    trace["files"] = files
    stem.with_suffix(".json").write_text(
        json.dumps(trace, indent=2, allow_nan=False) + "\n"
    )
    return trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranges", default=DEFAULT, help="20-byte program, in hex")
    p.add_argument("--sub", type=int, choices=[2, 3, 4, 6, 8], default=4)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--piece", type=int, choices=range(5))
    selection.add_argument(
        "--pieces", help="nonempty five-bit selection, part zero at right"
    )
    p.add_argument("--shift", type=int, nargs=3, help="translation in steps of 1/32")
    p.add_argument("--rotation", help="four-byte global rotation in hex")
    p.add_argument(
        "--surface",
        choices=[
            "old",
            "half",
            "band",
            "constant",
            "affine",
            "repair",
            "density_repair",
            "joined",
            "global",
        ],
        default="old",
    )
    p.add_argument("--spin", type=int, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--out", type=Path, default=Path("cache/assembly/mesh/table"))
    args = p.parse_args()
    with np.load(FILE) as w:
        model = Local(w)
    trace = save(
        model,
        bytes.fromhex(args.ranges),
        args.out,
        args.sub,
        args.piece,
        args.spin,
        method=args.surface,
        mask=args.pieces,
        shift=args.shift,
        rotation=args.rotation,
    )
    print(trace["files"], trace["fused"])


if __name__ == "__main__":
    main()
