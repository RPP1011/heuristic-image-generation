"""Independent PARIS mesh and motion labels. Evaluation only."""

import numpy as np
from scipy.spatial import cKDTree

from .data import ROOT


def surface(s, state, kind):
    path = ROOT / s / "gt" / state / f"{state}_{kind}_rotate.ply"
    header, b = path.read_bytes().split(b"end_header\n", 1)
    n = int(header.split(b"element vertex ")[1].splitlines()[0])
    if b"property double x" not in header:
        raise ValueError(header)
    xyz = np.frombuffer(b, dtype="<f8", count=n * 3).reshape(-1, 3)
    faces = np.frombuffer(
        b, dtype=[("count", "u1"), ("ids", "<u4", (3,))], offset=n * 24
    )
    assert np.all(faces["count"] == 3)
    a, b, c = xyz[faces["ids"]].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(832)
    idx = rng.choice(len(a), 200000, p=area / area.sum())
    u, v = rng.random((2, len(idx), 1))
    return (1 - u**0.5) * a[idx] + (u**0.5) * ((1 - v) * b[idx] + v * c[idx])


def distance(a, b):
    return cKDTree(b).query(a)[0]


def truth(name):
    import json

    from scipy.spatial.transform import Rotation

    info = json.loads((ROOT / name / "gt/trans.json").read_text())["trans_info"]
    kind = info["type"]
    axis = np.array(info["axis"]["d"], float)
    axis /= np.linalg.norm(axis)
    center = np.array(info["axis"]["o"], float)
    amount = info[kind]["r"] - info[kind]["l"]
    if kind == "rotate":
        r = Rotation.from_rotvec(axis * amount, degrees=True).as_matrix()
        return r, center - r @ center
    if kind == "translate":
        return np.eye(3), axis * amount
    raise ValueError(kind)
