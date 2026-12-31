"""Export existing pointing statistics and freeze all possible original pair sizes."""

import itertools
import json

import numpy as np

from affinity.generate import subject
from contours.generate import draw
from discovery.review import SET
from referents import generate as earlier

from .generate import ROOT
from .scale import shape, sizes

METHODS = ["baseline", "opposite", "transfer"]


def quantized():
    out = {}
    for phase in ("fit", "lessons"):
        with np.load(earlier.ROOT / (phase + "-evidence.npz")) as archive:
            for w in archive:
                count, mass, weighted = archive[w][:3]
                assert w not in out and (phase == "fit" or count == 8)
                out[w] = max(1, round(4096 * (np.exp(weighted / mass) - 0.035)))
    assert len(out) == 80
    return out


def sample(w, seed):
    modes = earlier.vocabulary(False)[w]
    i, rng = draw(w, seed, 0, modes)
    g, _, _ = subject(modes[i], rng, True, 1, np.zeros(3))
    return shape(g)


def predict(radii):
    words = sorted(SET["words"])
    shapes = {w: [sample(w, s) for s in SET["seeds"]] for w in words}
    pairs = list(itertools.combinations(words, 2))
    out = np.empty((len(pairs), 4, 3, 2))
    for i, (a, b) in enumerate(pairs):
        for j, (u, v) in enumerate(zip(shapes[a], shapes[b], strict=True)):
            out[i, j, 0] = [u[0], v[0]]
            for k, sign in enumerate([-1, 1], 1):
                transformed = sizes(u, v, radii[a], radii[b], sign)
                out[i, j, k] = [
                    x * p * q / (w * h)
                    for (x, w, h), (p, q) in zip([u, v], transformed, strict=True)
                ]
    assert out.shape == (2016, 4, 3, 2) and (out > 0).all()
    np.savez_compressed(
        ROOT / "predictions.npz",
        pairs=pairs,
        methods=METHODS,
        seeds=SET["seeds"],
        areas=out,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    data = quantized()
    (ROOT / "radii.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    predict(data)
