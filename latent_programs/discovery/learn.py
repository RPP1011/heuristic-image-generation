"""Fit a distribution of editable components from timed speech and quantized RGB."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import orjson

from assemblies.relations import dictionary
from codec import render

from .corpus import CACHE, OUT

SIDE = 96
N = SIDE // 4


def observations(rows):
    seen = defaultdict(list)
    for _, tr in rows:
        for i, (term, x, y, count) in enumerate(tr):
            # Priority depends only on narration order, duration and pointing.
            score = (
                2 * np.exp(-i / 12)
                + 0.45 * np.log1p(count / 10)
                + 0.6 * np.exp(-((x - 15.5) ** 2 + (y - 15.5) ** 2) / 110)
            )
            seen[term].append((score, x, y))
    for term, items in seen.items():
        top, x, y = max(items)
        yield term, top + 0.45 * np.log(len(items)), x, y


def roi(z, x, y):
    # Large centered subjects are often mentioned early. Keep context for missed clicks.
    return z[
        max(0, min(8, y - 12)) : max(0, min(8, y - 12)) + 24,
        max(0, min(8, x - 12)) : max(0, min(8, x - 12)) + 24,
    ]


def leaders(rows, grids):
    head = sorted(rows, reverse=True)[:64]
    scores = np.array([row[0] for row in head])
    observations = np.stack(
        [roi(grids[u], x, y)[:, :, :3] for _, u, x, y in head]
    ).astype("f")
    gray = observations.mean(-1)
    center = gray[:, 4:20, 4:20]
    detail = np.hypot(*np.gradient(gray, axis=(1, 2)))
    d = detail[:, 4:20, 4:20].mean((1, 2))
    edge = (detail.sum((1, 2)) - d * 256) / 320
    scores += 0.45 * np.clip((d - edge) / 2, -1, 1) + 0.3 * np.minimum(
        center.std((1, 2)) / 6, 1
    )
    # Choose independent pairs with mutually supported spatial structure.
    v = np.concatenate([gray, gray[:, :, ::-1]])
    low = v.reshape(len(v), 8, 3, 8, 3).mean((2, 4)).reshape(len(v), 64)
    low -= low.mean(1, keepdims=True)
    low /= np.maximum(np.linalg.norm(low, axis=1, keepdims=True), 1e-6)
    same, flip = np.split(low[: len(head)] @ low.T, 2, 1)
    quality = scores[:, None] + 0.45 * scores[None] + 1.2 * np.maximum(same, flip)
    np.fill_diagonal(quality, -np.inf)
    for _ in range(2):
        i, j = np.unravel_index(quality.argmax(), quality.shape)
        yield head[i], head[j], flip[i, j] > same[i, j]
        quality[[i, j]] = -np.inf
        quality[:, [i, j]] = -np.inf


def crop(obs, grids, book):
    _, uid, x, y = obs
    image = render(roi(grids[uid], x, y)[None], book)[0].round().astype("uint8")
    pt = np.array([x - np.clip(x - 12, 0, 8), y - np.clip(y - 12, 0, 8)]) * 4 + 2
    return image, pt


def foreground(im, pt):
    # Weak initialization only. No provided foreground pixels or shape.
    y, x = np.indices((SIDE, SIDE))
    r = np.hypot(x - pt[0], y - pt[1])
    data = np.where(r < 32, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
    data[[0, -1], :] = data[:, [0, -1]] = cv2.GC_BGD
    data[r < 5] = cv2.GC_FGD
    bg, fg = np.zeros((2, 1, 65), float)
    cv2.grabCut(im, data, None, bg, fg, 2, cv2.GC_INIT_WITH_MASK)
    mask = (data & 1).astype("uint8")
    _num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    obj = labels[pt[1], pt[0]]
    if stats[obj, 4] >= SIDE**2 * 0.04:
        area = stats[:, 4]
        keep = area >= (0.09 * stats[obj, 4])
        keep[0] = False
        mask = keep[labels].astype("uint8")
    elif mask.mean() < 0.07:
        # Abstain on segmentation. Attenuate clutter in the periphery.
        return np.clip(1.45 - r / 55, 0.05, 1).astype("f")
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(mask.astype("f"), (7, 7), 1.55)


def coupled(a, b, pa, pb, flip):
    # Subpixel registration for population fitting only. No displacement
    # field or individual appearance survives the quantized fit.
    if flip:
        b = b[:, ::-1].copy()
        pb = np.array([SIDE - 1 - pb[0], pb[1]])
    wa = foreground(a, pa)
    wb = foreground(b, pb)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow.setFinestScale(0)

    def gray(im):
        return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)

    d = flow.calc(gray(a), gray(b), None)
    d *= np.minimum(1, 13 / np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-7))
    coords = np.indices((SIDE, SIDE), dtype="f")[::-1].transpose(1, 2, 0).copy()

    # The more central, earlier observation has the larger vote.
    def warp(im, w):
        return cv2.remap(
            im.astype("f"),
            coords + w * d,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    u, v = warp(a, -0.22), warp(b, 0.78)
    mask = 0.67 * warp(wa, -0.22) + 0.33 * warp(wb, 0.78)
    mu = 0.61 * u + 0.39 * v
    mean = mu.mean((0, 1))
    rgb = mean + 1.25 * (mu - mean) + 0.72 * (mu - cv2.GaussianBlur(mu, (7, 7), 1.4))
    return rgb.clip(0, 255), mask


def quantize(rgb, mask, links, bank):
    n = rgb.shape[0] // 4
    blocks = (
        (rgb * 31 / 255)
        .reshape(n, 4, n, 4, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(n, n, 16, 3)
    )
    dc = blocks.mean(2)
    residual = blocks - dc[:, :, None]
    raw = residual.mean(3) @ bank.T / 16
    winners = raw.argmax(2)
    # Disjoint neighbors vote on motif type using the signed spatial table.
    evidence = np.zeros_like(raw)
    for k, (y, x) in enumerate(
        (y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if x or y
    ):
        s = np.s_[max(y, 0) : n + min(y, 0), max(x, 0) : n + min(x, 0)]
        p = np.s_[max(-y, 0) : n - max(y, 0), max(-x, 0) : n - max(x, 0)]
        evidence[s] += links[winners[p], k]
    labels = (raw + 0.18 * evidence).argmax(2)
    gain = np.einsum("yxkc,yxk->yxc", residual, bank[labels]) / 16
    alpha = mask.reshape(n, 4, n, 4).mean((1, 3)) * 31
    return np.rint(
        np.concatenate([labels[..., None], dc, gain, alpha[..., None]], 2)
    ).astype("int8")


def learn(episodes, grids, phase):
    with np.load(OUT / "neighbors.npz") as f:
        links = f["part"].reshape(64, 8, 64)
    book = np.load("run/book.npy")
    bank = dictionary()
    names = sorted(w for w in episodes if len(episodes[w]) >= 4)
    output = []
    counts = []
    for i, w in enumerate(names):
        cv2.setRNGSeed(327)
        records = episodes[w]
        modes = []
        used = set()
        for a, b, flip in leaders(records, grids):
            assert a[1] != b[1] and not {a[1], b[1]} & used
            used.update([a[1], b[1]])
            first, pa = crop(a, grids, book)
            second, pb = crop(b, grids, book)
            rgb, mask = coupled(first, second, pa, pb, flip)
            modes.append(quantize(rgb, mask, links, bank))
        output.append(modes)
        counts.append(len(records))
        if i % 250 == 0:
            print(phase, i, len(names), flush=True)
    np.savez_compressed(
        OUT / (phase + ".npz"), words=names, params=output, counts=counts
    )


def train():
    from concepts.index import photos

    from .freeze import digest

    cv2.setNumThreads(1)
    spec = json.loads((OUT / "challenge.json").read_text())
    assert spec["speech_sha"] == digest(CACHE / "speech.json")
    speech = orjson.loads((CACHE / "speech.json").read_bytes())
    grids = photos(False, {})
    episodes = defaultdict(list)
    for uid in spec["train"]:
        for w, priority, x, y in observations(speech[uid]):
            episodes[w].append((priority, uid, x, y))
    assert set(episodes).isdisjoint(spec["lessons"])
    learn(episodes, grids, "base")
    shared = [OUT / x for x in ("base.npz", "neighbors.npz", "spatial.json")] + [
        Path("run/assemblies/trained.json"),
        Path("run/book.npy"),
    ]
    before = {str(path): digest(path) for path in shared}
    new = defaultdict(list)
    for word, examples in spec["lessons"].items():
        assert len(examples) == 8 and not set(examples) & set(spec["train"])
        for uid in examples:
            for w, priority, x, y in observations(speech[uid]):
                if word == w:
                    new[w].append((priority, uid, x, y))
        assert len(new[word]) == 8
    learn(new, grids, "lessons")
    after = {str(path): digest(path) for path in shared}
    assert before == after
    (OUT / "retention.json").write_text(
        json.dumps({"before": before, "after": after}, indent=2) + "\n"
    )


if __name__ == "__main__":
    train()
