"""Compile an editable scene into the fixed 64-square token vocabulary."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from codec import encode
from confluence.code import book, decode
from sill.program import basis, coordinates, falloff

from .lettering import write_ids
from .patterns import coverage, pattern_for

S = 2
N = S * 256
cv2.setNumThreads(1)


def transform(group, groups):
    mat = np.eye(3)
    history = set()
    while group:
        if group in history:
            raise ValueError("Circular attachment")
        history.add(group)
        g = groups[group]
        m = cv2.getRotationMatrix2D(
            tuple(g["pivot"]), g.get("turn_deg", 0), g.get("scale", 1)
        )
        if g.get("mirror", False):
            # Reflect through the local pivot before the ordinary pose.
            m[:, 2] += 2 * g["pivot"][0] * m[:, 0]
            m[:, 0] *= -1
        m[:, 2] += g.get("shift", [0, 0])
        mat = np.vstack([m, [0, 0, 1]]) @ mat
        group = g.get("parent")
    return mat


def apply(m, xy):
    return xy @ m[:2, :2].T + m[:2, 2]


def curve(points, closed=False, count=8):
    v = np.asarray(points, float).reshape(-1, 2)
    if len(v) == 2:
        return v
    p = np.vstack([v[-1], v, v[:2]]) if closed else np.vstack([v[0], v, v[-1]])
    a, b, c, d = [p[i : len(p) - 3 + i, None] for i in range(4)]
    t = np.arange(count)[None, :, None] / count
    q = (
        b
        + 0.5
        * t
        * ((c - a) + t * ((2 * a - 5 * b + 4 * c - d) + t * (3 * b - 3 * c + d - a)))
    ).reshape(-1, 2)
    return q if closed else np.vstack([q, v[-1]])


def poly(obj):
    pts = np.asarray(obj["outline"], float).reshape(-1, 2)
    return curve(pts, True) if obj.get("smooth") else pts


def visibility(p, *, size=256, observe=None):
    # Only integer surface IDs are resolved here. No RGB surfaces are created.
    if not isinstance(size, int) or size < 1:
        raise ValueError("Image size must be a positive integer")
    n = size * S
    scale = n / 256
    ids = np.zeros((n, n), np.int32)
    depth = set()
    for i, obj in sorted(
        enumerate(p["surfaces"].values(), 1), key=lambda a: a[1]["depth"]
    ):
        if obj["depth"] in depth:
            raise ValueError("Duplicate depth")
        depth.add(obj["depth"])
        xy = apply(transform(obj["parent"], p["groups"]), poly(obj))
        if "text" in obj:
            if obj.get("smooth"):
                raise ValueError("A text frame must have four straight edges")
            write_ids(ids, i, scale * xy - 0.5, obj["text"])
        else:
            pts = np.rint((scale * xy - 0.5) * 256).astype("i4")
            cv2.fillPoly(ids, [pts], i, shift=8)
        if observe is not None:
            observe(i, ids)
    if ids.min() < 1:
        raise ValueError("Unspecified view rays")
    return ids


def ridge(coords, controls, sigma):
    path = curve(controls)
    # Densely sample the continuous center line to subpixel precision.
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    times = np.linspace(0, dist[-1], max(2, 1 + int(dist[-1] * 6)))
    path = np.stack([np.interp(times, dist, col) for col in path.T], 1)
    select = np.all(
        (coords >= path.min(0) - 4 * sigma) & (coords <= path.max(0) + 4 * sigma), 1
    )
    a = np.zeros(len(coords))
    if select.any():
        d = cKDTree(path).query(coords[select])[0]
        a[select] = np.exp(-0.5 * (d / sigma) ** 2)
    return a


def spot(x, y, v):
    cx, cy, rx, ry, *angle = v
    t = np.deg2rad(angle[0] if angle else 0)
    u = (x - cx) * np.cos(t) + (y - cy) * np.sin(t)
    w = (y - cy) * np.cos(t) - (x - cx) * np.sin(t)
    return np.exp(-0.5 * ((u / rx) ** 2 + (w / ry) ** 2))


def illumination(xy, values):
    x, y = xy.T
    t, d = coordinates(values["axis"], x, y)
    stops = values["section"]
    w = basis(d, [s["offset_px"] for s in stops])
    colors = np.array([s["rgb"] for s in stops], float)
    shift = np.array([s["rgb_change"] for s in stops], float)
    v = w @ colors + t[:, None] * (w @ shift)
    shade = values["shade"]
    bind = np.array([s["name"] in shade["on"] for s in stops], float)
    f = falloff(
        x - values["axis"]["center_px"][0],
        *shade["interval_px"],
        shade["transition_px"],
    )
    return v - (shade["drop"] * f * (w @ bind))[:, None]


def design(obj, xy, include_marks=True):
    x, y = xy.T
    box = np.asarray(obj["outline"]).reshape(-1, 2)
    u, v = ((xy - (box.min(0) + box.max(0)) / 2) / np.maximum(np.ptp(box, axis=0), 1)).T
    cols = {"base": np.ones(len(x))}
    if obj.get("tilt", "text" not in obj):
        cols.update(across=u, down=v)
    if obj.get("rounded"):
        cols.update(bend_x=u * u, bend_y=v * v, twist=u * v)
    names = (
        list(cols)
        + list(obj.get("light", {}))
        + list(obj.get("marks", {}))
        + ["contact"]
    )
    if len(set(names)) != len(names):
        raise ValueError("A shading parameter name is duplicated")
    for k, q in obj.get("light", {}).items():
        cols[k] = spot(x, y, q)
    if include_marks:
        for k, (width, *line) in obj.get("marks", {}).items():
            cols[k] = ridge(xy, line, width)
    return cols


def grain(xy, params):
    # Stationary material variation in the surface's own coordinates.
    strength, scale, angle, aspect, seed = params
    a = np.deg2rad(angle)
    x, y = xy.T
    u = (x * np.cos(a) + y * np.sin(a)) / (scale * aspect)
    v = (y * np.cos(a) - x * np.sin(a)) / scale
    noise = np.random.default_rng(seed)
    z = 0.0
    for f, volume in [(1, 0.9), (2, 0.55), (0.5, 0.35)]:
        values = noise.standard_normal((512, 512), dtype=np.float32)
        grid = np.column_stack((u, v)).astype("f") * f
        c = np.concatenate(
            [
                cv2.remap(
                    values,
                    part[:, None],
                    None,
                    cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_WRAP,
                )
                for part in np.array_split(grid, len(grid) // 30000 + 1)
            ]
        )
        z = z + volume * c.ravel()
    return (strength * z)[:, None]


def samples(p, ids):
    scale = ids.shape[0] / 256
    for i, (name, obj) in enumerate(p["surfaces"].items(), 1):
        ij = np.where(ids == i)
        if len(ij[0]):
            world = (np.stack(ij[::-1], 1) + 0.5) / scale
            xy = apply(np.linalg.inv(transform(obj["parent"], p["groups"])), world)
            yield name, obj, ij, xy


def shadow_field(p, ids):
    n = ids.shape[0]
    scale = n / 256
    cast = {}
    for group in {
        v["shadow_from"] for v in p["surfaces"].values() if "shadow_from" in v
    }:
        indices = []
        for i, v in enumerate(p["surfaces"].values(), 1):
            g = v["parent"]
            while g:
                if g == group:
                    indices.append(i)
                    break
                g = p["groups"][g].get("parent")
        # Distance to the projected geometry controls a contact-light term.
        occupied = np.isin(ids, indices)
        d = cv2.distanceTransform((~occupied).astype("u1"), cv2.DIST_L2, 5) / scale
        dx, dy = p["groups"][group].get("shadow_offset", [0, 0])
        light = cv2.warpAffine(
            occupied.astype("u1"),
            np.float32([[1, 0, dx * scale], [0, 1, dy * scale]]),
            (n, n),
        )
        distance = cv2.distanceTransform(1 - light, cv2.DIST_L2, 5) / scale
        cast[group] = 0.28 * np.exp(-d / 2.4) + 0.72 * np.exp(-distance / 3)
    return cast


def terms(obj, xy, ij, cast):
    cols = design(obj, xy)
    if "shadow_from" in obj:
        cols["contact"] = cast[obj["shadow_from"]][ij]
    return cols


def signal(p, *, marks=True, texture=True, size=256, probe=None):
    """Resample the scene at two samples per axis per output pixel.

    Rest coordinates and material parameters remain in 256-unit scene space.
    """
    ids = visibility(p, size=size, observe=probe.layer if probe else None)
    cast = shadow_field(p, ids)
    field = np.empty((*ids.shape, 3), dtype=np.float32)
    patterns = {k: pattern_for(p, o) for k, o in p["surfaces"].items()}
    for name, o, ij, xy in samples(p, ids):
        if "section" in o:
            values = illumination(xy, o)
        else:
            cols = terms(o, xy, ij, cast)
            if not marks:
                cols = {k: v for k, v in cols.items() if k not in o.get("marks", {})}
            values = np.stack(list(cols.values()), 1) @ np.array(
                [o["tone"][k] for k in cols]
            )
            if (pattern := patterns[name]) is not None:
                mat = transform(o["parent"], p["groups"])
                step = 256 / (size * S * np.linalg.norm(mat[:2, 0]))
                stripe = coverage(pattern, xy, step)
                delta = np.array(pattern[0]["color"]) - o["tone"]["base"]
                values += stripe[:, None] * delta
        if texture and "grain" in o:
            values += grain(xy, o["grain"])
        if probe is not None:
            probe.material(name, o, ij, values, None if "section" in o else cols)
        field[ij] = values
    return field.clip(0, 255).reshape(size, S, size, S, 3).mean((1, 3))


def compile_scene(p, *, marks=True, texture=True):
    field = signal(p, marks=marks, texture=texture)
    return {"tokens": encode(field[None], book())[0].tolist()}


def render(p, **options):
    return decode(compile_scene(p, **options))


def edited(p, patch):
    out = deepcopy(p)
    for path, change in patch.items():
        obj = out
        keys = path.split("/")
        for k in keys[:-1]:
            obj = obj[k]
        assert keys[-1] in obj
        obj[keys[-1]] = change
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument(
        "--patch", type=Path, help="Apply named structural edits before compiling."
    )
    parser.add_argument("--save-scene", type=Path)
    parser.add_argument(
        "--smooth", action="store_true", help="Disable procedural grain."
    )
    args = parser.parse_args()
    p = json.loads(args.scene.read_text())
    if args.patch:
        p = edited(p, json.loads(args.patch.read_text()))
    if args.smooth:
        for obj in p["surfaces"].values():
            obj.pop("grain", None)
    if args.save_scene:
        args.save_scene.write_text(json.dumps(p, indent=2) + "\n")
    z = compile_scene(p)
    Image.fromarray(decode(z)).save(args.output)
    if args.tokens:
        args.tokens.write_text(json.dumps(z, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
