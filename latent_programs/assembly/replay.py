"""Generate a shape or load its 20-byte code, change local densities and paint or move one group."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .partition import partition
from .program import WEIGHTS, K, P, Vocabulary, pack, points, unpack
from .render import ANGLES, view
from .rotor import unpack_rotation
from .sample import sample


def subtree(groups, path):
    if not 1 <= len(path) <= 5 or set(path) - {"0", "1"}:
        raise ValueError("paint expects a binary path of length 1 to 5")
    return (groups >> (5 - len(path))) == int(path, 2)


def intervene(xyz, mask, shift):
    if shift is None:
        return xyz
    delta = np.asarray(shift)
    if (
        delta.shape != (3,)
        or delta.dtype.kind not in "iu"
        or np.abs(delta.astype(float)).max() > 31
    ):
        raise ValueError("shift requires three whole steps in [-31, 31]")
    if not mask.any():
        raise ValueError("shift requires a nonempty selection")
    result = xyz.copy()
    result[mask] += delta / 32
    if (np.abs(result) > 1).any():
        raise ValueError("shift would leave the canonical cube")
    return result


def apply(model, code, updates, paint, piece=None, shift=None, rotation=None):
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
    partition_trace = None
    if piece is not None:
        if paint is not None or piece not in (0, 1, 2):
            raise ValueError("choose one piece from 0, 1, 2 or a binary prefix")
        pieces = partition(xyz)
        mask = pieces == piece
        partition_trace = [
            {
                "count": int((pieces == i).sum()),
                "min_y": float(xyz[pieces == i, 1].min()),
                "max_y": float(xyz[pieces == i, 1].max()),
            }
            for i in range(3)
        ]
    xyz = intervene(xyz, mask, shift)
    if rotation is not None:
        xyz = xyz @ unpack_rotation(bytes.fromhex(rotation))
    trace = {
        "rotation": rotation,
        "piece": piece,
        "cuts": partition_trace,
        "shift_steps": shift,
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
    source.add_argument("--ranges", help="20-byte exact-bounds object in hex")
    source.add_argument("--parts", help="20-byte coarse local object in hex")
    p.add_argument(
        "--spin",
        type=int,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="XYZ degrees around the inferred parent contact",
    )
    p.add_argument(
        "--branch", action="store_true", help="include children in a local edit"
    )
    source.add_argument("--seed", type=int, default=123)
    source.add_argument(
        "--joint",
        help="40 hex characters storing a 15-byte shape and 5-byte identity signature",
    )
    p.add_argument("--rotation", help="eight hex characters applied after local edits")
    p.add_argument("--set", action="append", default=[], metavar="SLOT=VALUE")
    source.add_argument(
        "--attached",
        type=int,
        metavar="SEED",
        help="choose a coherent completion at fixed novelty",
    )
    selection = p.add_mutually_exclusive_group()
    selection.add_argument(
        "--piece",
        type=int,
        choices=range(5),
        help="local part 0..4 or legacy upright band 0..2",
    )
    p.add_argument(
        "--shift",
        nargs=3,
        type=int,
        metavar=("X", "Y", "Z"),
        help="translate the orange group in units of 1/32",
    )
    selection.add_argument(
        "--pieces", help="five selection bits for local parts 4 through 0"
    )
    selection.add_argument("--paint", help="binary prefix of a five-bit slot address")
    p.add_argument("--out", type=Path, default=Path("cache/assembly/replay"))
    args = p.parse_args()
    try:
        if args.ranges is not None or args.parts is not None:
            from .local import FILE, Local
            from .part_edit import render_parts

            if args.paint is not None:
                raise ValueError("select a local group with --piece")
            path = FILE
            with np.load(path) as w:
                model = Local(w)
            exact = args.ranges is not None
            data = bytes.fromhex(args.ranges if exact else args.parts)
            image, trace = render_parts(
                model,
                data,
                exact,
                args.set,
                args.piece,
                args.spin,
                args.branch,
                args.shift,
                args.rotation,
                args.pieces,
            )
            source_trace = {"input": "ranges" if exact else "parts"}
        else:
            if args.pieces is not None:
                raise ValueError("--pieces requires --ranges or --parts")
            if args.branch or args.spin is not None:
                raise ValueError("use --ranges or --parts to enable contact edits")
            path = WEIGHTS
            with np.load(WEIGHTS) as w:
                model = Vocabulary(w, "learned")
            if args.attached is not None:
                from .contact import produce

                try:
                    source_trace = produce(model, 1, args.attached)
                except RuntimeError as error:
                    p.error(str(error))
                q = unpack(bytes.fromhex(source_trace["rows"][0]["attach"]))
            elif args.joint is not None:
                from .memory import Memory

                q, key = Memory(model).read(bytes.fromhex(args.joint))
                source_trace = {
                    "input": "joint",
                    "code": args.joint,
                    "signature": key.tolist(),
                }
            elif args.hex is None:
                q, source_trace = sample(
                    model.index, "context", np.random.default_rng(args.seed)
                )
                source_trace["seed"] = args.seed
            else:
                q, source_trace = unpack(bytes.fromhex(args.hex)), {"input": "hex"}
            image, trace = apply(
                model, q, args.set, args.paint, args.piece, args.shift, args.rotation
            )
    except ValueError as e:
        p.error(str(e))
    trace["source"] = source_trace
    trace["weights_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(args.out.with_suffix(".png"))
    args.out.with_suffix(".json").write_text(json.dumps(trace, indent=2) + "\n")
    print(
        trace["after"],
        trace["selected_points"],
        "painted points",
        trace.get("changed_cells", len(trace["updates"])),
        "changed cells" if "changed_cells" in trace else "prototype commands",
    )


if __name__ == "__main__":
    main()
