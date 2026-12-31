"""Compare one all-or-nothing veto to attenuating individual stereo samples."""

import numpy as np

from . import locked, partial, sightline, veto

METHODS = ("base", "near2", "near4", "shuffled", "partial")
CUTS = {"combined": 0.04, "veto": -0.046, "radius": 0.31}


def gains(cloud, o, r, cams, target):
    """Same total projected mass across candidate, depth and scramble controls."""
    blocked, trace = partial.prepare(cloud, o, r, cams, target)
    keep, _, _, w, _ = locked._prepare(cloud, o, r, cams, target)
    xyz = o + (cloud[:, :3].astype("f") - 127.5) * (r / 128)
    _, z = target.project(xyz[keep])
    attenuate = (1 - blocked) ** 4
    mass = float(w @ attenuate[keep])
    trace.update(mass=mass, original=float(w.sum()))
    result = {"base": None, "partial": attenuate}
    for name, f in [
        ("near2", np.exp(2 * (1 - z / r))),
        ("near4", np.exp(4 * (1 - z / r))),
        ("shuffled", np.random.default_rng(896).permutation(attenuate[keep])),
    ]:
        full = np.zeros(len(cloud), "f")
        full[keep] = f * (mass / (w @ f))
        result[name] = full
    return result, trace


def decide(cloud, o, r, cams, target, command):
    path = command["path"]
    _, trace = sightline.decision(cloud, o, r, cams, target, path, command["direction"])
    obstruction, evidence = veto.predict(cloud, o, r, cams, target, path)
    previous = trace["score"]
    key, _ = sightline.anchor.unpack(path)
    distance = float(np.linalg.norm((key - 127.5) / 128))
    return {
        "scores": {
            "combined": previous,
            "veto": min(previous, 2 * (0.90 - obstruction)),
            "radius": previous + distance,
        },
        "cosine": trace["cosine"],
        "clear": trace["clear"],
        "obstruction": obstruction,
        "layer": evidence,
    }


def draw(
    scene,
    o,
    r,
    cams,
    target,
    commands,
    tint=(20, -18, 6),
    *,
    method="partial",
    gate="combined",
):
    """Replay independently selected edits using only stored data and calibration."""
    cloud = scene.base
    factors, trace = gains(cloud, o, r, cams, target)
    selections = []
    results = []
    for command in commands:
        item = decide(cloud, o, r, cams, target, command)
        ids = scene.select(command["path"])
        show = item["scores"][gate] >= CUTS[gate]
        selections.append(ids if show else [])
        results.append(
            {
                **item,
                "show": show,
                "ids": ids.tolist(),
                "gain": (factors[method][ids].tolist() if method != "base" else None),
            }
        )
    base, edits = locked.draw(
        cloud, o, r, cams, target, selections, tint, gain=factors[method]
    )
    return (
        base,
        edits,
        {"rule": gate, "method": method, "image": trace, "decisions": results},
    )
