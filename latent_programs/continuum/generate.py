"""Generate a single RGB5 / detail grid from text. No alpha planes or object banks."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from codec import render, rgb
from continuum.grid import expand
from program import Model, features, tokens


class Canvas:
    def __init__(self):
        self.prior = Model()
        with np.load("run/continuum.npz") as f:
            self.trees = {
                n: {k.split("_", 1)[1]: f[k] for k in f if k.startswith(str(n) + "_")}
                for n in [8, 16]
            }

    def sample(self, text, seed, overrides=None):
        probs, found = self.prior.distribution(text)
        rng = np.random.default_rng(seed)
        layout = int(rng.choice(len(probs), p=probs))
        colors = self.prior.layouts[layout].astype("f") * (31 / 255)
        details = {}
        for n in [8, 16]:
            forced = None if overrides is None else overrides.get(n)
            colors, ids = expand(colors, self.trees[n], rng, forced)
            details[str(n)] = ids.tolist()
        base = np.rint(colors).clip(0, 31).astype(np.uint8)
        ctx, _ = features(rgb(base[None]))
        atoms = np.zeros_like(ctx[0])
        for k in np.unique(ctx):
            scores = self.prior.fine[k].ravel().astype(float)
            if not scores.sum():
                scores = self.prior.fine.sum(0).ravel().astype(float)
            mask = ctx[0] == k
            atoms[mask] = rng.choice(len(scores), mask.sum(), p=scores / scores.sum())
        grid = np.dstack([base, atoms % 256, atoms // 256]).astype("uint8")
        return grid, {
            "text": text,
            "seed": seed,
            "layout": layout,
            "recognized": found,
            "ignored": sorted(set(tokens(text)) - set(found)),
            "splits": details,
            "atoms": atoms.tolist(),
        }

    def replay(self, program):
        """Replay explicit split and detail codes, with no text or random sampling needed."""
        colors = self.prior.layouts[program["layout"]].astype("f") * (31 / 255)
        for n in [8, 16]:
            ids = np.array(program["splits"][str(n)])
            if (
                ids.shape != (n, n)
                or ids.dtype.kind not in "iu"
                or ids.min() < 0
                or ids.max() >= len(self.trees[n]["centers"])
            ):
                raise ValueError("invalid split codes")
            offsets = self.trees[n]["centers"][ids].reshape(n, n, 2, 2, 3)
            children = (colors[:, :, None, None, :] + offsets).clip(0, 31)
            colors = children.transpose(0, 2, 1, 3, 4).reshape(2 * n, 2 * n, 3)
        atoms = np.asarray(program["atoms"])
        if (
            atoms.shape != (32, 32)
            or atoms.dtype.kind not in "iu"
            or atoms.min() < 0
            or atoms.max() >= 4096
        ):
            raise ValueError("invalid detail codes")
        return np.dstack([np.rint(colors), atoms % 256, atoms // 256]).astype(np.uint8)

    def decode(self, grid):
        return Image.fromarray(
            np.rint(render(grid[None], self.prior.book)[0]).astype("uint8")
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("cache/canvas"))
    args = parser.parse_args()
    model = Canvas()
    grid, trace = model.sample(args.prompt, args.seed)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    model.decode(grid).save(args.out.with_suffix(".png"))
    args.out.with_suffix(".json").write_text(json.dumps(trace) + "\n")


if __name__ == "__main__":
    main()
