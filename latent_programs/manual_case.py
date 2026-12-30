"""Edit a 29-bit leaf of the trained tree decoder. No fitting or training."""

import json
from pathlib import Path

import numpy as np

from codec import GAIN
from predict import RUN, infer, library, visible
from vocabulary import decode, encode_tree, quadrants

# A bright surface with a narrow dark right edge. Selected by hand after inspection.
HAND = (26, 64, 12)


def write_tree(leaves):
    """A 16px root split into four 8px quadrants. Each has grey level, ID and gain."""
    if len(leaves) != 4:
        raise ValueError("four leaves required")
    grid = np.zeros((2, 2, 6), int)
    for i, (level, key, amp) in enumerate(leaves):
        if not (0 <= level < 32 and 0 <= key < 256 and 0 <= amp < 16):
            raise ValueError("invalid code")
        grid[i // 2, i % 2] = [1, level, level, level, key, amp]
    return encode_tree([None, grid, np.array([[[-1]]])], 2)


def encode_one(tile, book):
    q = int(np.round(tile.mean() * 31 / 255))
    score = book @ (tile - tile.mean()) / 64
    key = int(score.argmax())
    amp = int(np.argmin(abs(GAIN - score[key])))
    return q, key, amp


def solve(x):
    levels = library("joint")
    b = levels[1]
    x = x.reshape(-1)
    parts = quadrants(x[None])[0]
    choice, _, pred = infer(levels[2], x[visible(16, 3)], 16, corner=3)
    auto = encode_one(pred[8:, 8:].ravel(), b)
    full = encode_one(parts[3], b)
    other = [encode_one(a, b) for a in parts[:3]]
    candidates = b[:, None, :] * GAIN[None, :, None]

    def loss(q):
        tile = (q * 255 / 31 + candidates).clip(0, 255)
        return ((tile - parts[3]) ** 2).mean(-1)

    scores = np.stack([loss(q) for q in range(32)])
    best = tuple(map(int, np.unravel_index(scores.argmin(), scores.shape)))
    results = {}
    for name, leaf in [
        ("predicted", auto),
        ("manual", HAND),
        ("observed", full),
        ("best", best),
    ]:
        bits = write_tree(other + [leaf])
        assert len(bits) == 117
        image = decode(bits, levels[:3], 16)[..., 0]
        error = float(np.sqrt(((image[8:, 8:].ravel() - parts[3]) ** 2).mean()))
        results[name] = {"leaf": leaf, "bits": bits, "rmse": error}
    return {"context": other, "choice": choice, "cases": results}


def build(source, output):
    z = np.load(source)
    target = z["16"][np.flatnonzero(z["ids"] == 7816)[0]]
    result = solve(target)
    print(json.dumps(result, indent=2))
    data = {
        **result,
        "target": target.tolist(),
        "dictionary": library("joint")[1].tolist(),
        "gains": GAIN.tolist(),
    }
    html = (
        (RUN.parent / "manual_view.html")
        .read_text()
        .replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    )
    Path(output).write_text(html)


if __name__ == "__main__":
    import sys

    build(
        sys.argv[1] if len(sys.argv) > 1 else "cache/predict_examples.npz",
        "manual_case.html",
    )
