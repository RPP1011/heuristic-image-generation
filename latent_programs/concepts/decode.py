"""Project a word's signed response to a writable grid and render with the frozen book."""

import json
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from codec import rgb
from knowledge.render import decoder
from program import features

from .model import OUT, Learner


@lru_cache(maxsize=1)
def moments():
    with np.load(OUT / "projection.npz", allow_pickle=False) as p:
        return p["mean"], p["cov"], p["cross"] * p["scale"]


def project(bank):
    """Anonymous probe covariance with each filter, per response standard deviation."""
    mean, cov, cross = moments()
    scale = np.sqrt(np.maximum((bank * (bank @ cov)).sum(1), 1e-10))
    return ((bank @ cross) / scale[:, None]).reshape(len(bank), *mean.shape)


def quantized(directions, strength):
    mean = moments()[0]
    return np.clip(np.rint(mean + strength * directions), 0, [31, 31, 31, 15]).astype(
        np.uint8
    )


@lru_cache(maxsize=1)
def pattern_cdf():
    hist = decoder().fine.astype(np.float64)
    hist += 0.001
    return np.cumsum(hist, axis=-1) / hist.sum(-1, keepdims=True)


def latent(values, seed=23):
    """Word evidence gives color and gain. Shared texture prior supplies pattern IDs."""
    color = values[..., :3]
    gain = values[..., 3]
    ctx, _ = features(rgb(color)[None])
    cdf = pattern_cdf()[ctx[0], gain]
    u = np.random.default_rng(seed).random((*gain.shape, 1))
    pattern = (cdf < u).sum(-1).clip(0, 255)
    return np.concatenate((color, pattern[..., None], gain[..., None]), axis=-1).astype(
        np.uint8
    )


def decode(learner, word, seed=23, strength=2.5, stage="revised"):
    if not learner.evidence(word, stage)[0] and stage != "unseen":
        raise ValueError("teach this word before decoding")
    if not np.isfinite(strength) or abs(strength) > 8:
        raise ValueError("use a finite strength between -8 and 8")
    direction = project(learner.compile(word, stage)[None])[0]
    return latent(quantized(direction, strength), seed)


def export(learner, word, out, seed, strength, stage):
    out.mkdir(parents=True, exist_ok=True)
    for label, amount in [("favors", strength), ("neutral", 0), ("opposes", -strength)]:
        z = decode(learner, word, seed, amount, stage)
        np.save(out / f"{label}.npy", z)
        Image.fromarray(decoder().decode(z)).save(out / f"{label}.png")
    info = {
        "term": word,
        "support": learner.evidence(word, stage)[0],
        "seed": seed,
        "strength": strength,
        "stage": stage,
    }
    (out / "decode.json").write_text(json.dumps(info, indent=2) + "\n")


def sheet():
    m = Learner()
    # Fixed across common subjects and backgrounds. No fitting on this list.
    words = [
        "sky",
        "grass",
        "water",
        "snow",
        "person",
        "bird",
        "car",
        "train",
        "tree",
        "building",
        "road",
        "mountain",
        "table",
        "chair",
        "bottle",
        "food",
    ]
    board = Image.new("RGB", (4 * 240 + 48, 4 * 174 + 102), "#f6f6f0")
    pen = ImageDraw.Draw(board)
    pen.text(
        (24, 14),
        "What the learned filters favor and oppose",
        fill="#153936",
        font=ImageFont.load_default(size=26),
    )
    pen.text(
        (24, 52),
        "Left  +2.5 response SD      Right  -2.5 response SD      Same texture seed in every tile",
        fill="#345551",
        font=ImageFont.load_default(size=16),
    )
    for j, word in enumerate(words):
        x = 24 + j % 4 * 240
        y = 93 + j // 4 * 174
        pen.text((x, y), word, fill="#153936", font=ImageFont.load_default(size=17))
        for i, sign in enumerate([1, -1]):
            z = decode(m, word, strength=2.5 * sign)
            im = Image.fromarray(decoder().decode(z))
            board.paste(
                im.resize((110, 110), Image.Resampling.LANCZOS), (x + i * 113, y + 27)
            )
    board.save(OUT / "decoded.png")


if __name__ == "__main__":
    sheet()
