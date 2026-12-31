"""Numpy-only inference for the learned grammar and editable image programs."""

import re
from functools import cached_property
from pathlib import Path

import numpy as np

from codec import GAIN, color_code, render, rgb, unpack

ROOT = Path(__file__).resolve().parent
NCTX = 128


def tokens(text):
    return sorted(set(re.findall("[a-z]{2,}", text.lower())))


def features(color):
    """Keys depend on visible color only. The missing pattern ID cannot leak into them."""
    g = color.mean(-1, dtype=np.float32)
    p = np.pad(g, ((0, 0), (1, 1), (1, 1)), mode="edge")
    left, right = p[:, 1:-1, :-2], p[:, 1:-1, 2:]
    up, down = p[:, :-2, 1:-1], p[:, 2:, 1:-1]
    dx, dy = (right - left) * 0.5, (down - up) * 0.5
    lap = g - (left + right + up + down) * 0.25
    mag = np.hypot(dx, dy)
    angle = np.rint(np.arctan2(dy, dx) * (4 / np.pi)).astype(int) % 8
    ctx = (
        angle + 8 * np.digitize(mag, [3, 12, 32]) + 32 * np.digitize(lap, [-13, 0, 13])
    )
    # One radial attention head over color, local slope and curvature.
    key = np.concatenate((color / 64, np.stack([dx, dy, lap], -1) / 20), -1)
    return ctx, key.astype(np.float32)


def attend(keys, ids, gains, queries, temp):
    """Mask one ID per query independently. Other patterns and all gains are observed."""
    b = len(ids)
    q = keys[np.arange(b)[:, None], queries]
    dist = ((q[:, :, None, :] - keys[:, None, :, :]) ** 2).sum(-1)
    invisible = (gains[:, None, :] == 0) | (
        queries[:, :, None] == np.arange(ids.shape[1])
    )
    score = np.where(invisible, -np.inf, -dist / temp)
    weights = np.exp(score - np.maximum(score.max(-1, keepdims=True), -1e20))
    weights /= np.maximum(1e-20, weights.sum(-1, keepdims=True))
    votes = np.zeros((*queries.shape, 256), np.float32)
    np.add.at(
        votes,
        (
            np.arange(b)[:, None, None],
            np.arange(queries.shape[1])[None, :, None],
            ids[:, None, :],
        ),
        weights,
    )
    return votes, weights


def combine(prior, votes, alpha):
    w = alpha * (votes.sum(-1, keepdims=True) > 0)
    return (1 - w) * prior + w * votes


def recolor(code, mask, delta):
    """Explicit intervention in RGB units. No other field changes."""
    result = code.copy()
    result[mask, :3] = color_code(rgb(code[mask, :3]) + np.asarray(delta))
    return result


class Model:
    def __init__(self, folder=ROOT / "run"):
        self.folder = Path(folder)
        with np.load(Path(folder) / "grammar.npz") as f:
            self.__dict__.update({k: f[k] for k in f.files})
        self.book = np.load(Path(folder) / "book.npy")
        self.lex = {s: i for i, s in enumerate(self.words)}
        self.verbs = {s: i for i, s in enumerate(self.edit_words)}

    def distribution(self, text):
        found = [w for w in tokens(text) if w in self.lex]
        prior = (self.layout_count + 1) / (
            self.layout_count.sum() + len(self.layout_count)
        )
        logp = np.log(prior + 1e-12)
        for w in found:
            counts = self.word_count[self.lex[w]]
            logp += np.log(
                (counts + 15 * prior) / (counts.sum() + 15) / (prior + 1e-12)
            )
        p = np.exp(logp - logp.max())
        return p / p.sum(), found

    def generate(self, text="", seed=23, layout=None, strength=0.7):
        rng = np.random.default_rng(seed)
        p, found = self.distribution(text)
        if layout is None:
            layout = int(rng.choice(len(p), p=p))
        if not 0 <= layout < len(p):
            raise ValueError("Unknown layout")
        color = self.layouts[[layout]]
        # Counts select a (gain, pattern) pair at each scale. No photo is retrieved.
        for hist in (self.coarse, self.fine):
            ctx, _ = features(color)
            pair = np.empty(ctx.shape, int)
            for k in np.unique(ctx):
                weights = hist[k].ravel().astype(float)
                if not weights.sum():
                    weights = hist.sum(0).ravel().astype(float)
                pair[ctx == k] = rng.choice(
                    len(weights), (ctx == k).sum(), p=weights / weights.sum()
                )
            ids, gain = pair % 256, pair // 256
            if color.shape[1] == 8:
                detail = unpack(self.book[ids] * GAIN[gain][..., None])
                base = color.repeat(4, 1).repeat(4, 2)
                color = rgb(color_code(base + strength * detail[..., None]))
        code = np.concatenate([color_code(color), ids[..., None], gain[..., None]], -1)
        return code[0].astype(np.uint8), {
            "layout": layout,
            "recognized": found,
            "seed": seed,
        }

    def attention(self, code, row, col):
        colors = rgb(code[None, ..., :3])
        ctx, key = features(colors)
        votes, a = attend(
            key.reshape(1, -1, 6),
            code[None, ..., 3].reshape(1, -1),
            code[None, ..., 4].reshape(1, -1),
            np.array([[row * 32 + col]]),
            self.temp,
        )
        prior = self.prior[ctx[0, row, col]]
        prob = combine(prior, votes[0, 0], self.alpha)
        return prob, a[0, 0].reshape(32, 32)

    def repair(self, code, row, col):
        out = code.copy()
        prob, weights = self.attention(code, row, col)
        out[row, col, 3] = prob.argmax()
        return out, weights

    def edit(self, code, text, mask):
        words = [w for w in tokens(text) if w in self.verbs]
        if not words:
            raise ValueError("No trained edit terms in the instruction")
        if not mask.any():
            raise ValueError("The selection is empty")
        source = (rgb(code[mask, :3]).mean(0) - 128) / 64
        delta = (
            self.bias
            + source @ self.source_map
            + self.delta[[self.verbs[w] for w in words]].sum(0)
        )
        return recolor(code, mask, delta), {"terms": words, "delta": delta.tolist()}

    def decode(self, code):
        return render(code[None], self.book)[0].round().astype(np.uint8)

    @cached_property
    def _pointer(self):
        """Load the optional pointer weights once per model, on first use."""
        with np.load(self.folder / "ground.npz") as f:
            return {w: i for i, w in enumerate(f["names"])}, f["weight"]

    def ground(self, code, phrase):
        """A word heatmap is statistical evidence, not an object segmentation."""
        lookup, weights = self._pointer
        found = [w for w in tokens(phrase) if w in lookup]
        if not found:
            raise ValueError("No trained pointer terms in the phrase")
        pos, col = weights[[lookup[w] for w in found]].sum(0)
        c = code[..., :3] // 8
        return (
            pos.reshape(8, 8).repeat(4, 0).repeat(4, 1)
            + col[c[..., 0] * 16 + c[..., 1] * 4 + c[..., 2]]
        )
