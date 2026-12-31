"""Combine a color request and a geometric edit in any of the three support settings."""

import argparse
import json
from pathlib import Path

from PIL import Image

from discovery.geometry import decode
from pigments.generate import apply, parse

from .shape import MODELS
from .shape import plan as bend


def plan(
    prompt,
    seed=23,
    *,
    fit=2,
    subject=1,
    mix=None,
    whole=False,
    models=MODELS,
    warp=bend,
):
    pairs, relation = parse(prompt, models[fit].vocabulary())
    words = [w for w, _ in pairs]
    bare = (" " + relation + " ").join(words) if relation else words[0]
    z = models[fit].plan(bare, seed)
    apply(z, pairs, whole=whole)
    if mix is not None:
        other = warp(bare, seed, subject=subject, fit=fit, mix=mix)
        for cell, target in zip(
            z["groups"][subject]["parts"],
            other["groups"][subject]["parts"],
            strict=True,
        ):
            cell.update({key: target[key] for key in ("x", "y", "warp")})
    return z


def main(planner=plan):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--subject", type=int, default=1)
    p.add_argument("--fit", type=int, choices=range(3), default=2)
    p.add_argument("--mix", type=float, nargs=3)
    p.add_argument("--whole", action="store_true")
    p.add_argument("--out", type=Path, default=Path("drawing"))
    args = p.parse_args()
    try:
        z = planner(
            args.prompt,
            args.seed,
            fit=args.fit,
            subject=args.subject,
            mix=args.mix,
            whole=args.whole,
        )
    except ValueError as e:
        p.error(str(e))
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "state.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(decode(z)).save(args.out / "image.png")


if __name__ == "__main__":
    main()
