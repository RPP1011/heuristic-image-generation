"""Select a persistent 3-byte center on a source camera ray from RGB stereo codes."""

import numpy as np


def center(xyz, origin, radius, budget=64):
    """Encode a world location as an editable lattice neighborhood."""
    scaled = (np.asarray(xyz) - origin) * (128 / radius) + 127.5
    if scaled.shape != (3,) or not np.isfinite(scaled).all() or radius <= 0:
        raise ValueError("invalid center")
    code = np.rint(scaled).clip(0, 255).astype(np.uint8)
    return f"!{code.tobytes().hex()}/{budget}"


def unpack(path):
    if not path.startswith("!"):
        raise ValueError("expected lattice center")
    key, count = path[1:].split("/")
    if len(key) != 6 or len(bytes.fromhex(key)) != 3 or int(count) <= 0:
        raise ValueError("expected three bytes and positive count")
    return np.frombuffer(bytes.fromhex(key), dtype=np.uint8).astype(int), int(count)


def vote(cloud, origin, radius, camera, click, *, quantile=0.15, source=True):
    """Estimate depth once. Replaying the returned path needs no camera or image."""
    click = np.asarray(click, dtype=float)
    if (
        click.shape != (2,)
        or not np.isfinite(click).all()
        or np.any(click < 0)
        or np.any(click > 127)
        or not 0 < quantile < 1
        or radius <= 0
    ):
        raise ValueError("invalid query")
    pts = origin + (cloud[:, :3].astype("f") - 127.5) * (radius / 128)
    uv, z = camera.project(pts)
    nominal = float((origin - camera.center) @ camera.rotation[:, 2])
    distance = np.linalg.norm(uv - click, axis=1)
    near = np.flatnonzero(
        (distance < 13) & (z > 0) & (np.abs(z - nominal) < 0.6 * radius)
    )
    near = near[np.argsort(z[near], kind="stable")]
    trace = {"samples": len(near), "origin_depth": nominal, "quantile": quantile}
    if not len(near):
        depth = nominal
        trace["fallback"] = "plane"
    else:
        confidence = (cloud[near, 5] & 31) / 31
        own = (cloud[near, 5] >> 5) == 0
        w = np.exp(-0.5 * (distance[near] / 2) ** 2) * (0.08 + confidence**2)
        if source:
            w *= 0.01 + own
        cdf = w.cumsum() / w.sum()
        idx = near[np.searchsorted(cdf, [quantile, 0.5, 0.85])]
        depth = float(z[idx[0]])
        trace.update(
            winner=int(idx[0]),
            source_fraction=float(w[own].sum() / w.sum()),
            median=float(z[idx[1]]),
            far=float(z[idx[2]]),
        )
    trace["depth"] = depth
    return center(camera.center + depth * camera.rays(click), origin, radius), trace
