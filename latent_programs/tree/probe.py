"""Ask for one extra calibrated depth map where two plausible orders disagree."""

import json
import sys
from pathlib import Path

import numpy as np

from joints.infer import nn

from .fit import DEV, HELD, ROOT, cloud
from .program import edit, levels


def alternative(m):
    parent = m["parent"]
    edges = [(i, j) for i, j in enumerate(parent) if j >= 0]
    if not edges:
        return None
    # Prefer a pair for which each motion includes most of the other.
    i, j = max(edges, key=lambda e: min(m["overlap"][e], m["overlap"][e[::-1]]))
    swap = np.arange(len(parent))
    swap[i], swap[j] = j, i
    alt = parent[swap].copy()
    alt[alt >= 0] = swap[alt[alt >= 0]]
    masks = m["raw"].copy()
    for child in np.argsort(-levels(alt)):
        if alt[child] != -1:
            masks[alt[child]] |= masks[child]
    action = np.isin(np.arange(len(parent)), [i, j]).astype(float)
    return action, {**m, "parent": alt, "masks": masks}


def request(name):
    with np.load(ROOT / f"{name}.npz") as model:
        m = dict(model)
    action, alt = alternative(m)
    a, b = [edit(t, action) for t in (m, alt)]
    with np.load(ROOT / f"{name}_sensor.npz") as data:
        poses = data["poses"]
    # Maximize transverse separation between the predicted positions.
    diff = a - b
    lateral = [np.linalg.norm(diff @ p[:3, :2], axis=1).mean() for p in poses]
    np.savez(
        ROOT / f"{name}_request.npz",
        action=action,
        index=np.argmax(lateral),
        lateral=lateral,
    )


def select(name):
    with np.load(ROOT / f"{name}.npz") as model:
        m = dict(model)
    action, alt = alternative(m)
    with (
        np.load(ROOT / f"{name}_sensor.npz") as data,
        np.load(ROOT / f"{name}_probe.npz") as obs,
        np.load(ROOT / f"{name}_request.npz") as req,
    ):
        index = int(req["index"])
        assert np.array_equal(req["action"], action)
        assert np.allclose(obs["pose"], data["poses"][index])
        points, _ = cloud(obs["depth"][None], obs["pose"][None], float(data["focal"]))
    losses = [np.minimum(nn(edit(t, action), points), 0.06).mean() for t in (m, alt)]
    chosen = alt if losses[1] < losses[0] else m
    trace = {
        "name": name,
        "action": action.tolist(),
        "camera": index,
        "losses": np.asarray(losses).tolist(),
        "initial": m["parent"].tolist(),
        "alternative": alt["parent"].tolist(),
        "selected": chosen["parent"].tolist(),
    }
    return chosen, trace


if __name__ == "__main__":
    if sys.argv[1:] == ["request"]:
        for name in DEV + HELD:
            request(name)
    else:
        rows = []
        for name in DEV + HELD:
            _, trace = select(name)
            rows.append(trace)
            print(trace)
        Path("run/tree_probes.json").write_text(json.dumps(rows, indent=2) + "\n")
