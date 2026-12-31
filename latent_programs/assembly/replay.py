"""Generate a shape or load its 20-byte code, change local densities and paint a subtree."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .program import WEIGHTS, K, P, Vocabulary, pack, points, unpack
from .render import ANGLES, view
from .sample import sample


def subtree(groups, path):
    if not 1 <= len(path) <= 5 or set(path) - {"0", "1"}:
        raise ValueError("paint expects a binary path of length 1 to 5")
    return (groups >> (5 - len(path))) == int(path, 2)


def apply(model, code, updates, paint):
    q = unpack(pack(code))
    changes = []
    for spec in updates:
        slot, value = map(int, spec.split("="))
        if not (0 <= slot < P and 0 <= value < K):
            raise ValueError("slot and value must be in 0..31")
        changes.append(
            {"slot": slot, "path": f"{slot:05b}", "from": int(q[slot]), "to": value}
        )
        q[slot] = value
    field = model.decode(q)
    xyz, ids = points(field)
    groups = model.groups[ids]
    mask = subtree(groups, paint) if paint is not None else np.zeros(len(ids), bool)
    trace = {
        "before": pack(code).hex(),
        "after": pack(q).hex(),
        "updates": changes,
        "paint": paint,
        "selected_points": int(mask.sum()),
        "points_per_slot": np.bincount(groups, minlength=P).tolist(),
        "changed_cells": int((model.decode(code) != field).sum()),
        "angles": ANGLES,
    }
    return np.hstack([view(xyz, i, mask)[0] for i in range(len(ANGLES))]), trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--hex", help="40 hexadecimal characters")
    source.add_argument("--seed", type=int, default=123)
    p.add_argument("--set", action="append", default=[], metavar="SLOT=VALUE")
    p.add_argument("--paint", help="binary prefix of a five-bit slot address")
    p.add_argument("--out", type=Path, default=Path("cache/assembly/replay"))
    args = p.parse_args()
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    try:
        if args.hex is None:
            q, source_trace = sample(
                model.index, "context", np.random.default_rng(args.seed)
            )
            source_trace["seed"] = args.seed
        else:
            q, source_trace = unpack(bytes.fromhex(args.hex)), {"input": "hex"}
        image, trace = apply(model, q, args.set, args.paint)
    except ValueError as e:
        p.error(str(e))
    trace["source"] = source_trace
    trace["weights_sha256"] = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(args.out.with_suffix(".png"))
    args.out.with_suffix(".json").write_text(json.dumps(trace, indent=2) + "\n")
    print(
        trace["after"],
        trace["selected_points"],
        "painted points",
        trace["changed_cells"],
        "changed cells",
    )


if __name__ == "__main__":
    main()
