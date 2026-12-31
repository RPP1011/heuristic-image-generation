"""Paired conditional draws from movable part words, with no input shape."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.distance import cdist

from .coherence import metrics
from .local import FILE, Local
from .part_words import HALF_EXTENTS, pack, unpack
from .render import view

ROOT = Path("cache/assembly")
SEED = 58742
MODES = ("uniform", "conditional")


def geometry(words):
    return np.concatenate(
        ((words[..., :3].astype(float) + 0.5) / 16 - 1, HALF_EXTENTS[words[..., 3:6]]),
        axis=-1,
    )


def energy(part, existing):
    """Penalize free space to the closest box and large volume intrusions."""
    a, b = geometry(part), geometry(existing)
    offset = np.abs(a[:, None, :3] - b[None, :, :3])
    radius = a[:, None, 3:] + b[None, :, 3:]
    gap = np.linalg.norm(np.maximum(offset - radius, 0), axis=2).min(1)
    overlap = np.minimum(
        np.maximum(radius - offset, 0), 2 * np.minimum(a[:, None, 3:], b[None, :, 3:])
    )
    smaller = 8 * np.minimum(a[:, None, 3:].prod(2), b[None, :, 3:].prod(2))
    fraction = overlap.prod(2) / smaller
    return gap / 0.045 + 5 * np.maximum(fraction - 0.20, 0).sum(1)


def triples(code):
    return {tuple(sorted(t)) for t in combinations(code, 3)}


class Sampler:
    def __init__(self, index):
        self.index = np.asarray(index)
        self.words = self.index.reshape(-1, 8)
        self.boxes = geometry(self.words)
        self.forbidden = set()
        for row in self.index:
            self.forbidden.update(triples(map(bytes, row)))

    def novel(self, words):
        keys = [bytes(w.astype(self.index.dtype)) for w in words]
        return len(set(keys)) == 5 and self.forbidden.isdisjoint(triples(keys))

    def pool(self, anchor, slot, used, rng):
        """Sample a shell in center and half-extent distance from a seed word."""
        word = self.index[anchor, slot]
        distance = np.linalg.norm(self.boxes - geometry(word), axis=1)
        allowed = (self.words[:, 6] == word[6]) & (distance >= 0.10)
        allowed.reshape(-1, 5)[list(used)] = False
        candidates = np.flatnonzero(allowed)
        ids = candidates[np.argsort(distance[candidates], kind="stable")]
        if len(ids) < 32:
            return None
        radius = distance[ids[rng.integers(16, min(160, len(ids)))]]
        eligible = ids[np.abs(distance[ids] - radius) <= 0.10 * radius]
        # One word per donor. Keep the entire donor out of subsequent pools.
        unique = np.unique(eligible // 5, return_index=True)[1]
        if len(unique) < 8:
            return None
        return rng.choice(eligible[unique], min(len(unique), 24), replace=False)

    def draw(self, anchor, rng):
        base = self.index[anchor]
        mass = base[:, 6].astype(float)
        order = np.argsort(-mass - rng.random(5) * 0.1)
        keep = [int(order[0]), int(rng.choice(order[1:]))]
        current = {name: base.copy() for name in MODES}
        used = {anchor}
        steps = []
        for slot in [int(j) for j in order if j not in keep]:
            ids = self.pool(anchor, slot, used, rng)
            if ids is None:
                return None
            options = self.words[ids]
            values = energy(options, current["conditional"][keep])
            weights = np.exp(values.min() - values)
            p = weights / weights.sum()
            chosen = {"uniform": 0, "conditional": int(rng.choice(len(ids), p=p))}
            for name, idx in chosen.items():
                current[name][slot] = options[idx]
            used.update((ids // 5).tolist())
            steps.append(
                {
                    "slot": slot,
                    "donor_word_ids": ids.tolist(),
                    "conditional_probability": p.round(8).tolist(),
                    "choice": chosen,
                }
            )
            keep.append(slot)
        if not all(self.novel(w) for w in current.values()):
            return None
        trace = {"anchor": int(anchor), "kept": keep[:2], "steps": steps}
        for name, w in current.items():
            dist = cdist(geometry(w), self.boxes).reshape(5, -1, 5)
            symmetric = 0.5 * (dist.min(0).mean(1) + dist.min(2).mean(0))
            trace[name] = {
                "hex": pack(w).hex(),
                "anchor_distance": float(
                    np.linalg.norm(geometry(w) - geometry(base), axis=1).mean()
                ),
                "nearest_box_distance": float(symmetric.min()),
            }
        return trace


def generate(index, count=128):
    sampler = Sampler(index)
    rng = np.random.default_rng(SEED)
    rows = []
    for attempt, anchor in enumerate(rng.permutation(len(index)), 1):
        row = sampler.draw(anchor, rng)
        if row is None:
            continue
        row["attempt"] = attempt
        rows.append(row)
        if len(rows) == count:
            return rows
    raise ValueError("Too few qualifying pairs")


def score(rows, model):
    gallery = []
    for i, row in enumerate(rows):
        images = []
        for name in MODES:
            record = row[name]
            xyz, _ = model.decode(unpack(bytes.fromhex(record["hex"])), power=4)
            rgb, masks = zip(*(view(xyz, j) for j in range(3)), strict=True)
            record.update(metrics(xyz, np.stack(masks)))
            if i < 7:
                images.extend(rgb)
        if images:
            gallery.append(images)
    return gallery


def summary(rows):
    idx = np.random.default_rng(1188).integers(len(rows), size=(10000, len(rows)))
    result = {}
    for key in (
        "loose3d",
        "loose2d",
        "area",
        "anchor_distance",
        "nearest_box_distance",
    ):
        a, b = [np.array([r[name][key] for r in rows]) for name in MODES]
        change = b - a
        result[key] = {
            "uniform": float(a.mean()),
            "conditional": float(b.mean()),
            "difference": float(change.mean()),
            "interval": np.quantile(change[idx].mean(1), [0.025, 0.975]).tolist(),
            "lower": int((b < a).sum()),
        }
    result["distinct"] = {
        name: len({row[name]["hex"] for row in rows}) for name in MODES
    }
    return result


def sheet(gallery, rows, path):
    """Same scale, three views each. Show the first seven pairs without sorting."""
    size = 153
    image = Image.new("RGB", (1234, 171 + len(gallery) * 164), "#f6f8f7")
    d = ImageDraw.Draw(image)

    def label(x, y, s, n=16, bold=False, ink="#183437"):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        d.text((x, y), s, fill=ink, font=ImageFont.truetype(face, n), anchor="lt")

    label(24, 18, "Assembling five movable parts without an input image", 31, True)
    label(
        24,
        65,
        "First seven paired draws. Both keep the same two parts and replace three. Percentages show points outside the largest component.",
        16,
    )
    label(24, 115, "Draw", 14, True)
    for j, title in enumerate(("Uniform choice", "Conditioned on neighboring boxes")):
        left = 85 + 574 * j
        label(left, 106, title, 20, True)
        label(left + 479, 111, "Loose", 15, True)
        d.line((left, 135, left + 539, 135), fill="#7ba9a2", width=2)
    half = 44
    for row in gallery:
        for frame in row:
            y, x = np.nonzero((frame != 232).any(2))
            if len(y):
                half = max(
                    half, min(64, int(np.ceil(np.abs(np.r_[x, y] - 63.5).max())) + 2)
                )
    for i, frames in enumerate(gallery):
        y = 147 + 164 * i
        label(24, y + 69, f"{i + 1:02d}", 18, True)
        for k, frame in enumerate(frames):
            left = 85 + 574 * (k // 3)
            tile = (
                Image.fromarray(frame)
                .crop((64 - half, 64 - half, 64 + half, 64 + half))
                .resize((size, size), Image.Resampling.BICUBIC)
            )
            image.paste(tile, (left + 158 * (k % 3), y))
            if k % 3 == 2:
                value = rows[i][MODES[k // 3]]["loose3d"]
                label(left + 479, y + 69, f"{value:.1%}", 15, True, "#006b61")
    image.save(path)


def main():
    cv2.setNumThreads(1)
    with np.load(FILE, allow_pickle=False) as w:
        model = Local(w)
    rows = generate(model.index)
    print(len(rows), rows[-1]["attempt"], flush=True)
    gallery = score(rows, model)
    stats = summary(rows)
    print(stats, flush=True)
    report = {
        "seed": SEED,
        "weights_sha256": hashlib.sha256(FILE.read_bytes()).hexdigest(),
        "summary": stats,
        "rows": rows,
    }
    Path("run/assembly_part_generate.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n"
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    sheet(gallery, rows, ROOT / "part_generate.png")


if __name__ == "__main__":
    main()
