"""Write a scene directly or intervene at a selected level of a prompt plan."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from affinity.generate import subject
from claims import generate
from contours.generate import draw
from discovery.geometry import decode
from pigments.generate import apply

from .scene import PARENTS, SEED, mixed, planted, uncolored


def combination(modes, index, code, pose=0):
    shape, _, ids = modes[pose if code[0] == "1" else index]
    material, ctx, _ = modes[pose if code[1] == "1" else index]
    state = material.copy()
    state[..., 7] = shape[..., 7]
    return state, ctx, ids


def swap(word, base, code, roles=(0, 1), *, seed=SEED, pose=0):
    modes = generate.vocabulary()[word]
    rng = np.random.default_rng(seed)
    exposure, tint = rng.uniform(0.95, 1.06), rng.normal(0, 0.43, 3)
    z = deepcopy(base)
    for i in roles:
        idx, local = draw(word, seed, i, modes)
        g, _, _ = subject(
            combination(modes, idx, code, pose), local, True, exposure, tint
        )
        g.update({key: z["groups"][i + 1][key] for key in PARENTS})
        z["groups"][i + 1] = g
    return apply(z, [(word, "red"), (word, "blue")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("noun", choices=sorted(generate.vocabulary()))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=Path("scene"))
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--direct",
        action="store_true",
        help="Write the first learned pose twice, bypassing prompt inference",
    )
    choice.add_argument(
        "--layers", metavar="BITS", help="Setting, placement, local template, pigment"
    )
    choice.add_argument(
        "--swap",
        choices=["00", "01", "10", "11"],
        help="Exchange outline and/or appearance with a learned pose",
    )
    parser.add_argument("--pose", type=int, default=0)
    parser.add_argument("--role", choices=["both", "upper", "lower"], default="both")
    args = parser.parse_args()
    if not args.swap and (args.pose or args.role != "both"):
        parser.error("Use --pose and --role with --swap")
    if not 0 <= args.seed < 2**32:
        parser.error("Use an unsigned 32-bit seed")
    if args.direct:
        z = planted(args.noun)
    else:
        base = uncolored(args.noun, args.seed)
        if args.swap:
            modes = generate.vocabulary()[args.noun]
            if not 0 <= args.pose < len(modes):
                parser.error(f"Choose a pose from 0 to {len(modes) - 1}")
            roles = {"both": (0, 1), "upper": (0,), "lower": (1,)}[args.role]
            z = swap(args.noun, base, args.swap, roles, seed=args.seed, pose=args.pose)
        else:
            code = args.layers if args.layers is not None else "0000"
            if len(code) != 4 or set(code) - set("01"):
                parser.error("Choose four binary digits for --layers")
            z = mixed(args.noun, base, code)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "state.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(decode(z)).save(args.out / "image.png")


if __name__ == "__main__":
    main()
