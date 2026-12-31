"""Build a coastal illustration from text using a small procedural vocabulary."""

import argparse
import json
from pathlib import Path

from PIL import Image

from tabby.fit import dump
from tabby.large import wide_roundtrip
from tabby.program import signal

from .draw import Part, scene
from .plan import plan
from .subjects import birds, foreground, landmark, sails, shore
from .weather import colors, islands, sky, water


def build(spec):
    c = colors(spec["resolved"]["time"])
    p = scene()
    sky(p, spec, c)
    islands(p, spec, c)
    water(p, spec, c)
    shore(p, spec, c)
    landmark(p, spec, c)
    sails(p, spec, c)
    birds(p, spec)
    foreground(p, spec, c)
    title = spec["resolved"]["title"]
    if title:
        a = Part(p, "heading", (128, 33))
        w = min(103, 10 * len(title))
        a.rect(
            -w,
            -11,
            w,
            11,
            c["type"],
            text={"value": title.upper(), "fit": "stretch", "font": "sans-bold"},
            name="title",
        )
        a.star(0, 19, 4, 4.5, c["type"])
        for u, v in ((-39, -7), (7, 39)):
            a.rect(u, 18.72, v, 19.28, c["type"])
    paper = Part(p, "paper")
    for edge in (
        (0, 0, 256, 8),
        (0, 248, 256, 256),
        (0, 8, 8, 248),
        (248, 8, 256, 248),
    ):
        paper.rect(*edge, "fff1d2", grain=2)
    return p


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--seed", default=2, type=int)
    parser.add_argument("--size", default=1024, type=int)
    parser.add_argument("--out", type=Path, default=Path("drawing"))
    parser.add_argument("--codec", action="store_true")
    args = parser.parse_args()
    if args.size <= 0 or args.codec and args.size % 4:
        parser.error("Use a positive image size, divisible by 4 for the codec.")
    try:
        spec = plan(args.prompt, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    p = build(spec)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plan.json").write_text(json.dumps(spec, indent=2) + "\n")
    (args.out / "scene.json").write_text(dump(p))
    field = signal(p, size=args.size)
    image = wide_roundtrip(field) if args.codec else field.round().astype("u1")
    Image.fromarray(image).save(args.out / "image.png")
    if spec["unparsed"]:
        print("Unparsed words", spec["unparsed"])
    print(args.out, len(p["surfaces"]), "surfaces")


if __name__ == "__main__":
    run()
