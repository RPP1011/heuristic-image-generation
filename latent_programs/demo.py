"""Render or edit a saved program, encode a local image or sample a layout."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode
from compositions import RADII, Compositions, members
from program import Model, recolor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--image", type=Path)
    group.add_argument("--program", type=Path)
    group.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--layout", type=int, choices=None)
    parser.add_argument(
        "--box", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM")
    )
    parser.add_argument(
        "--where",
        help="Save a heatmap and select the top scoring 10%% of cells, including ties",
    )
    parser.add_argument("--shift", nargs=3, type=float)
    parser.add_argument("--edit", help="Predict a regional mean color shift only")
    parser.add_argument("--repair", nargs=2, type=int, metavar=("ROW", "COLUMN"))
    parser.add_argument(
        "--method", choices=["hand", "original", "multiscale"], default="multiscale"
    )
    parser.add_argument("--out", type=Path, default=Path("sample.png"))
    args = parser.parse_args()
    m = Model()
    report = {}
    if args.image:
        with Image.open(args.image) as im:
            code = encode(
                np.asarray(im.convert("RGB").resize((128, 128), Image.Resampling.BOX))[
                    None
                ],
                m.book,
            )[0]
    elif args.program:
        code = np.load(args.program, allow_pickle=False)
        if (
            code.shape != (32, 32, 5)
            or code.dtype != np.uint8
            or code[..., :3].max() > 31
            or code[..., 4].max() > 15
        ):
            parser.error("Invalid program")
    else:
        code, report = m.generate(args.prompt, args.seed, args.layout)
    mask = np.ones((32, 32), bool)
    if args.box:
        x, y, r, b = args.box
        if not (0 <= x < r <= 32 and 0 <= y < b <= 32):
            parser.error("Box must be nonempty in 0..32 cell coordinates")
        mask[:] = False
        mask[y:b, x:r] = True
    if args.where:
        heat = m.ground(code, args.where)
        mask &= heat >= np.percentile(heat, 90)
        pixels = 255 * (heat - heat.min()) / max(1e-8, np.ptp(heat))
        Image.fromarray(pixels.astype("uint8")).resize((128, 128), 0).save(
            args.out.with_suffix(".heat.png")
        )
    if args.edit:
        code, report["edit"] = m.edit(code, args.edit, mask)
    if args.shift:
        code = recolor(code, mask, args.shift)
    if args.repair:
        i, j = args.repair
        if not (0 <= i < 32 and 0 <= j < 32):
            parser.error("Coordinates must be in 0..31")
        groups = Compositions(m)
        results = groups.inspect(code, i, j)
        best = int(results[args.method].argmax())
        report["method"] = args.method
        report["predicted_id"] = best
        report["probability"] = float(results[args.method][best])
        report["group_members"] = {r: members(32 * i + j, r).tolist() for r in RADII}
        report["top_attention_sources_by_head"] = [
            [
                [int(k // 32), int(k % 32), float(weights.flat[k])]
                for k in weights.ravel().argsort()[-5:][::-1]
                if weights.flat[k] > 0
            ]
            for weights in results["maps"]
        ]
        code[i, j, 3] = best
    Image.fromarray(m.decode(code)).save(args.out)
    np.save(args.out.with_suffix(".npy"), code)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
