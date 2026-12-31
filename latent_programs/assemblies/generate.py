"""A prompt compiler and a separate decoder. No training data or reader required."""

import json
import re
from functools import lru_cache

import cv2
import numpy as np

from codec import encode, render

from .relations import OFF, ROOT, K, dictionary

SYNTAX = r"\b(?:to the )?(left of|right of|above|below|beside|next to|and)\b"
POSITIONS = np.stack(
    np.meshgrid(np.arange(0, 21, 2), np.arange(0, 21, 2)), axis=-1
).reshape(-1, 2)


@lru_cache(maxsize=2)
def weights(aligned=False):
    with (
        np.load(ROOT / ("aligned.npz" if aligned else "modes.npz")) as f,
        np.load(ROOT / "relations.npz") as g,
    ):
        assert np.array_equal(f["words"], g["words"])
        return (
            {t: i for i, t in enumerate(f["words"])},
            f["params"],
            g["part"].reshape(K, 8, K),
        )


def parse(text, vocab):
    tokens = re.findall("[a-z]+", text.lower())
    if len(tokens) > 1:
        tokens = [w for w in tokens if w not in ("a", "an", "the")]
    if len(tokens) != 1 or tokens[0] not in vocab:
        raise ValueError(
            f"Expected one supported term per subject, got {text!r}. Try --words."
        )
    return tokens[0]


def codes(image, links, bank):
    """Quantize a 24x24 aggregate into addressable, overlapping 4x4 motifs."""
    xx, yy = POSITIONS.T
    iy, ix = np.indices((4, 4)).reshape(2, 16)
    patches = image[yy[:, None] + iy, xx[:, None] + ix]
    dc = patches.mean(1)
    color = patches - dc[:, None]
    gray = color.mean(-1)
    dots = gray @ bank.T / 16
    energy = dots.max(1)
    ids = dots.argmax(1)
    # A nearby high-contrast context at a disjoint address votes for this type.
    # Offset is relative to the neighbor, including the sign.
    evidence = np.zeros_like(dots)
    strength = np.zeros(len(dots))
    for k, (dy, dx) in enumerate(OFF):
        y = yy - 4 * dy
        x = xx - 4 * dx
        sel = (x >= 0) & (y >= 0) & (x <= 20) & (y <= 20)
        q = (y[sel] // 2) * 11 + x[sel] // 2
        w = np.minimum(energy[q] / 4, 1)
        evidence[sel] += w[:, None] * links[ids[q], k]
        strength[sel] += w
    adjusted = dots + 1.5 * evidence / np.maximum(1, strength[:, None])
    ids = adjusted.argmax(1)
    ac = np.einsum("nlc,nl->nc", color, bank[ids]) / 16
    return (
        np.column_stack(
            (POSITIONS, ids, np.rint(dc).clip(0, 31), np.rint(ac).clip(-16, 16))
        )
        .astype(int)
        .tolist()
    )


def plan(prompt, seed=23, *, linked=True, aligned=False, blend=False):
    vocab, params, links = weights(aligned)
    term = prompt.strip().lower()
    parts = [term] if term in vocab else re.split(SYNTAX, term)
    if len(parts) not in (1, 3):
        raise ValueError("Use one or two terms with a single relation")
    words = [parse(t, vocab) for t in parts[::2]]
    pair = len(words) == 2
    if pair:
        centers = (
            [[24, 12], [24, 36]]
            if parts[1] in ("above", "below")
            else [[12, 24], [36, 24]]
        )
        if parts[1] in ("right of", "below"):
            centers.reverse()
    else:
        centers = [[24, 24]]
    groups = []
    for j, (w, p) in enumerate(zip(words, centers, strict=True)):
        rng = np.random.default_rng([seed, j])
        mode = rng.choice(3, p=[0.55, 0.30, 0.15])
        mu, axis = params[vocab[w], mode].astype("f") / 4
        # All four independent source coefficients are in [.10,.40].
        image = mu + rng.uniform(-0.6, 0.6) * axis
        if rng.integers(2):
            image = image[:, ::-1]
        avg = image.mean((0, 1))
        image = avg + (image - avg) * rng.uniform(1.35, 1.7)
        image += 0.48 * (image - cv2.GaussianBlur(image, (5, 5), 1.2))
        nodes = codes(image, links if linked else links * 0, dictionary())
        groups.append(
            {"center": p, "size": 24 if pair and not blend else 48, "nodes": nodes}
        )
    z = {"background": [20, 20, 20], "shared": {}, "groups": groups}
    if blend and pair:
        z["blend"] = True
    return z


def expand(nodes, bank, shared):
    image = np.zeros((24, 24, 3), np.float32)
    cover = np.zeros((24, 24, 1), np.float32)
    window = np.outer([1, 3, 3, 1], [1, 3, 3, 1])[:, :, None]
    for x, y, t, r, g, b, dr, dg, db in nodes:
        if not (0 <= x <= 20 and 0 <= y <= 20 and 0 <= t < K):
            raise ValueError("invalid address or motif")
        base = np.array([r, g, b]) + np.array(shared.get(str(t), [0, 0, 0]))
        block = base + bank[t].reshape(4, 4, 1) * [dr, dg, db]
        image[y : y + 4, x : x + 4] += window * block
        cover[y : y + 4, x : x + 4] += window
    return image / np.maximum(cover, 1), np.minimum(cover, 1)


def decode(z):
    """The explicit program suffices. Scene coordinates are in 4 px cells."""
    bank = dictionary()
    canvas = np.full((192, 192, 3), z["background"], np.float32)
    blend = z.get("blend", False)
    if blend:
        total = np.zeros_like(canvas)
        mass = np.zeros((192, 192, 1), np.float32)
    for group in z["groups"]:
        cx, cy = group["center"]
        size = group["size"]
        if not (0 < size <= 96):
            raise ValueError("size must be in 1..96")
        low, alpha = expand(group["nodes"], bank, z["shared"])
        # Feather the edges of smaller fields into one common backdrop.
        a = np.arange(24)
        if blend:
            taper = np.sin((a + 0.5) * np.pi / 24) ** 2
            alpha *= np.outer(taper, taper)[:, :, None]
        elif size < 48:
            fall = np.minimum(1, np.minimum(a + 0.5, 23.5 - a) / 3)
            alpha *= np.outer(fall, fall)[:, :, None]
        up = cv2.resize(low, (size * 4,) * 2, interpolation=cv2.INTER_CUBIC)
        alpha = cv2.resize(alpha, (size * 4,) * 2, interpolation=cv2.INTER_LINEAR)[
            ..., None
        ]
        x, y = 4 * cx - 2 * size, 4 * cy - 2 * size
        i, j = max(0, -y), max(0, -x)
        rect = np.s_[max(0, y) : max(0, y + size * 4), max(0, x) : max(0, x + size * 4)]
        dst = canvas[rect]
        h, w = dst.shape[:2]
        if h * w:
            weight = alpha[i : i + h, j : j + w]
            if blend:
                total[rect] += weight * up[i : i + h, j : j + w]
                mass[rect] += weight
            else:
                dst += weight * (up[i : i + h, j : j + w] - dst)
    if blend:
        np.divide(total, mass, out=canvas, where=mass > 0)
    book = np.load("run/book.npy")
    grid = encode(np.clip(canvas[None] * 255 / 31, 0, 255), book)
    return render(grid, book)[0].round().astype(np.uint8)


def written():
    # Created directly without a prompt, encoder, photo or stored example.
    nodes = [[9, 10, 12, 26, 12, 4, 5, 5, 5], [13, 10, 4, 9, 18, 20, 6, 5, 4]]
    return {
        "background": [10, 10, 10],
        "shared": {},
        "groups": [
            {"center": [x, 24], "size": 48, "nodes": [p.copy() for p in nodes]}
            for x in (12, 36)
        ],
    }


def main():
    from argparse import ArgumentParser
    from pathlib import Path

    from PIL import Image

    p = ArgumentParser(
        description="One learned term or two terms joined by left of, right of, above, below, beside or and."
    )
    p.add_argument("prompt", nargs="?")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument(
        "--blend",
        action="store_true",
        help="Overlap the two fields on a continuous canvas",
    )
    p.add_argument("--aligned", action="store_true")
    p.add_argument("--words", action="store_true")
    p.add_argument("--read", type=Path)
    p.add_argument("--out", type=Path, default=Path("drawing"))
    args = p.parse_args()
    if args.words:
        print(" ".join(weights()[0]))
        return
    if not args.prompt and not args.read:
        p.error("provide a prompt or --read path/to/state.json")
    try:
        z = (
            json.loads(args.read.read_text())
            if args.read
            else plan(args.prompt, args.seed, aligned=args.aligned, blend=args.blend)
        )
    except ValueError as e:
        p.error(str(e))
    image = decode(z)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "state.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(image).save(args.out / "image.png")


if __name__ == "__main__":
    main()
