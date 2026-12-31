"""Generate novel 20-byte programs before accessing evaluation images."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fetch import ROOT
from .program import WEIGHTS, K, P, Vocabulary, pack, points
from .render import view


def sample(index, mode, rng):
    if mode == "record":
        row = int(rng.integers(len(index)))
        return index[row].copy(), {"row": row}
    if mode not in ("independent", "context"):
        raise ValueError("unknown policy")
    costs = np.zeros(len(index), int)
    trace = []
    values = np.zeros(P, int)
    for i in rng.permutation(P):
        weight = np.exp(-1.25 * costs) if mode == "context" else np.ones(len(index))
        votes = np.bincount(index[:, i], weights=weight, minlength=K)
        p = votes / votes.sum()
        v = int(rng.choice(K, p=p))
        values[i] = v
        costs += index[:, i] != v
        trace.append([int(i), v, round(float(p[v]), 5), int(costs.min())])
    return values, {"decisions": trace}


def equivalence(model):
    same = np.stack(
        [np.unique(bank, axis=0, return_inverse=True)[1].ravel() for bank in model.bank]
    )
    return same


def generate(model, n=128):
    out = {}
    equal = equivalence(model)
    rows = equal[np.arange(P), model.index]
    for mode in ["record", "independent", "context"]:
        rng = np.random.default_rng(1079)
        proposals = []
        for _ in range(n):
            q, trace = sample(model.index, mode, rng)
            distance = (model.index != q).sum(1).min()
            exact = (rows == equal[np.arange(P), q]).all(1).any()
            f = model.decode(q)
            proposals.append(
                {
                    "hex": pack(q).hex(),
                    "slots": int(distance),
                    "known_density": bool(exact),
                    "trace": trace,
                    "xyz": points(f)[0] if np.any(f) else np.empty((0, 3)),
                }
            )
        out[mode] = proposals
    return out


def images(xyz):
    return np.stack([view(xyz, j)[1] for j in range(3)])


def overlaps(samples, targets):
    values = []
    for j in range(3):
        a = samples[:, j].reshape(len(samples), -1).astype("f")
        b = targets[:, j].reshape(len(targets), -1).astype("f")
        shared = a @ b.T
        values.append(
            shared / np.maximum(1, a.sum(1)[:, None] + b.sum(1)[None, :] - shared)
        )
    return np.mean(values, axis=0)


def sheet(out, path):
    board = Image.new("RGB", (1120, 1270), "#f6f8f8")
    d = ImageDraw.Draw(board)

    def label(x, y, s, n=17, bold=False):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", n
        )
        d.text((x, y), s, fill="#183538", font=font)

    label(28, 18, "Generating new programs without an input image", 30, True)
    label(
        28,
        67,
        "First eight draws per method. Each pair shows the same code from two cameras. Numbers count slots changed",
        17,
    )
    label(
        28,
        91,
        "from the closest training program out of 32. Zero indicates an exact training code.",
        17,
    )
    for j, title in enumerate(
        ["Training code", "Independent choices", "Context-conditioned"]
    ):
        x = 24 + j * 362
        label(x, 133, title, 20, True)
        for i, r in enumerate(list(out.values())[j][:8]):
            y = 175 + 134 * i
            for v in range(2):
                im = (
                    Image.fromarray(view(r["xyz"], v)[0])
                    .crop((23, 23, 105, 105))
                    .resize((128, 128))
                )
                board.paste(im, (x + v * 132, y))
            label(x + 273, y + 52, f"{r['slots']}/32", 15)
    board.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gallery-only",
        action="store_true",
        help="render the first eight draws with no dataset",
    )
    args = parser.parse_args()
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    ROOT.mkdir(parents=True, exist_ok=True)
    output = generate(model, 8 if args.gallery_only else 128)
    sheet(output, ROOT / "samples.png")
    if args.gallery_only:
        return

    import h5py

    ids = [
        r["id"] for r in json.loads(Path("run/assembly_test.json").read_text())["cases"]
    ]
    with h5py.File(ROOT / "test0.h5") as f:
        refs = f["data"][ids]
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        targets = np.stack(list(pool.map(images, refs)))
        for mode, rows in output.items():
            masks = np.stack(list(pool.map(images, [r.pop("xyz") for r in rows])))
            sims = overlaps(masks, targets)
            summary = {
                "novel_codes": sum(r["slots"] > 0 for r in rows),
                "novel_fields": sum(not r["known_density"] for r in rows),
                "median_changes": float(np.median([r["slots"] for r in rows])),
                "sample_to_test": float(sims.max(1).mean()),
                "test_to_sample": float(sims.max(0).mean()),
                "distinct": len({r["hex"] for r in rows}),
            }
            report[mode] = {"summary": summary, "rows": rows}
            print(mode, summary, flush=True)
    Path("run/assembly_samples.json").write_text(
        json.dumps(report, allow_nan=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
