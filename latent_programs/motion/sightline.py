"""A two-byte estimate of a persistent surface's outward viewing direction."""

import numpy as np

from . import anchor, arc_track


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def pack(direction):
    """Octahedral projection to two signed grid coordinates."""
    vec = np.asarray(direction, float)
    if vec.shape != (3,) or not np.isfinite(vec).all() or not np.any(vec):
        raise ValueError("need nonzero finite direction")
    x, y, z = vec / np.abs(vec).sum()
    uv = np.array([x, y])
    if z < 0:
        uv = (1 - np.abs(uv[::-1])) * np.where(uv < 0, -1, 1)
    return np.rint(127 * uv).astype(np.int8).tobytes().hex()


def unpack(code):
    q = np.frombuffer(bytes.fromhex(code), dtype=np.int8)
    if len(q) != 2 or -128 in q:
        raise ValueError("invalid direction")
    uv = q.astype(float) / 127
    z = 1 - np.abs(uv).sum()
    if z < 0:
        uv = (1 - np.abs(uv[::-1])) * np.where(uv < 0, -1, 1)
    return unit(np.r_[uv, z])


def track_plane(values, i, click, cam, point, r):
    """Estimate a tangent normal from independently triangulated adjacent pixels."""
    depth, quality, _, _, _, dist = (a[i] for a in values)
    offsets = np.indices((7, 7)).reshape(2, -1).T - 3
    xy = (click + offsets[np.linalg.norm(offsets, axis=1) <= 3]).clip(0, 127)
    offsets = (cam.center - point) / r + cam.rays(xy) * depth[:, None]
    w = np.minimum(1, quality / 30) * np.exp(-0.5 * (dist / 3) ** 2)
    w[(quality < 10) | (np.linalg.norm(offsets, axis=1) > 0.06)] = 0
    normal = unit(cam.center - point)
    n = int((w > 0).sum())
    if n < 5:
        return normal, 0.0, n
    w = w / w.sum()
    offsets -= w @ offsets
    eig, basis = np.linalg.eigh((offsets * w[:, None]).T @ offsets)
    direction = basis[:, 0]
    if direction @ normal < 0:
        direction = -direction
    reliability = (eig[1] - eig[0]) / (eig[1] + 1e-6) * min(1, n / 12)
    return direction, float(reliability), n


def locate(cloud, o, r, cam, arc, clicks):
    _, high, views, _ = arc
    values = arc_track.gather(high, views, o, r, np.asarray(clicks, float))
    rows = []
    for i, click in enumerate(clicks):
        base, _ = anchor.vote(cloud, o, r, cam, click)
        path, trace = arc_track.estimate(values, i, cam, click, o, r, base)
        xyz = o + (anchor.unpack(path)[0] - 127.5) * r / 128
        source = unit(cam.center - xyz)
        radial = (xyz - o) / r
        plane, trust, n = track_plane(values, i, click, cam, xyz, r)
        rows.append(
            {
                "click": click.tolist(),
                "path": path,
                "tracking": trace,
                "origin_ray": source.tolist(),
                "radial": radial.tolist(),
                "plane": plane.tolist(),
                "reliability": trust,
                "support": n,
            }
        )
    return rows


def compile_edits(cloud, o, r, cams, arc, clicks):
    """Resolve each selection once. The saved program needs only path and direction."""
    from . import facing

    if not len(clicks):
        return []
    records = locate(cloud, o, r, cams[0], arc, clicks)
    for t in records:
        _, data = facing.predict(cloud, o, r, cams, cams[0], t["path"])
        surface = np.array(data["facing"])
        ray = np.array(t["origin_ray"])
        radial = np.array(t["radial"])
        plane = np.array(t["plane"]) * t["reliability"]
        vectors = {
            "source": ray,
            "radial": radial,
            "simple": ray + 4 * radial,
            "facing": surface,
            "joint": surface + 2 * radial + 0.5 * plane,
        }
        t["directions"] = {
            k: pack(val if np.linalg.norm(val) > 1e-9 else ray)
            for k, val in vectors.items()
        }
        t["direction"] = t["directions"]["joint"]
        t["geometry"] = data
    return records


def decision(cloud, o, r, cams, target, path, direction):
    """Visibility query without the source observations, click or diagnostic trace."""
    from . import blockers

    key, _ = anchor.unpack(path)
    xyz = o + (key - 127.5) * r / 128
    ray = unit(target.center - xyz)
    cosine = float(unpack(direction) @ ray)
    clear, details = blockers.predict(cloud, o, r, cams, target, path)
    score = cosine + 0.30 * (2 * clear - 1)
    return score >= 0.04, {
        "score": score,
        "cosine": cosine,
        "clear": clear,
        "depth": details,
    }


def draw(scene, o, r, cams, target, commands, tint=(20, -18, 6)):
    """Render independent tints. Visibility never changes the stored membership."""
    from . import locked

    selections = []
    decisions = []
    for cmd in commands:
        path = cmd["path"]
        ids = scene.select(path)
        show, why = decision(scene.base, o, r, cams, target, path, cmd["direction"])
        selections.append(ids if show else [])
        decisions.append({"show": show, "ids": ids.tolist(), **why})
    base, edits = locked.draw(scene.base, o, r, cams, target, selections, tint)
    return base, edits, decisions
