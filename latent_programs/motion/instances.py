"""Frozen two-way, same-category retrieval across independent MOVi-E scenes.

The protocol in INSTANCES.md was specified before counting repeated IDs.
Only the evaluation harness knows IDs and masks. Matching uses RGB statistics.
"""

import hashlib
import json
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tfrecord import example_pb2

import codec
from motion import source

MIN_PIXELS = 64


@dataclass
class Scene:
    name: str
    rgb: np.ndarray
    segmentation: np.ndarray
    assets: list
    categories: list
    areas: np.ndarray

    def representatives(self):
        best = {}
        for i, asset in enumerate(self.assets):
            peak = self.areas[i].max()
            if peak >= MIN_PIXELS and (
                asset not in best or peak > self.areas[best[asset]].max()
            ):
                best[asset] = i
        return best


def decode(raw):
    data = example_pb2.Example.FromString(raw).features.feature

    def images(key):
        return np.stack(
            [
                cv2.imdecode(np.frombuffer(frame, np.uint8), -1)
                for frame in data[key].bytes_list.value
            ]
        )

    assets = [a.decode() for a in data["instances/asset_id"].bytes_list.value]
    classes = list(data["instances/category"].int64_list.value)
    mask = images("segmentations")
    if (
        not all(assets)
        or len(classes) != len(assets)
        or mask.shape != (24, 128, 128)
        or mask.max() > len(assets)
    ):
        raise ValueError("unexpected instance metadata or masks")
    area = np.stack(
        [np.bincount(m.ravel(), minlength=len(assets) + 1)[1:] for m in mask], axis=1
    )
    return Scene(
        data["metadata/video_name"].bytes_list.value[0].decode(),
        images("video")[..., ::-1].copy(),
        mask,
        assets,
        classes,
        area,
    )


def read(shard):
    path = source.ROOT / source.name("test", shard)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != source.SHA256.get(path.name):
        raise ValueError(f"unexpected hash: {path}")
    with path.open("rb") as f:
        while header := f.read(12):
            size = struct.unpack("<Q", header[:8])[0]
            if not 0 < size < 40_000_000:
                raise ValueError("unexpected record size")
            data = f.read(size)
            if len(data) != size or len(f.read(4)) != 4:
                raise EOFError
            yield decode(data)


def frames(positive, negative):
    """Shared reference frame with largest smaller area, then spaced extras."""
    support = np.minimum(positive, negative).copy()
    result = []
    for _ in range(3):
        best = int(support.argmax())
        if support[best] < MIN_PIXELS:
            break
        result.append(best)
        support[max(0, best - 5) : best + 6] = 0
    return result


def episodes(scenes):
    """Enumerate ordered trials without favoring the most frequent scene."""
    reps = [s.representatives() for s in scenes]
    queries = defaultdict(list)
    for q, representatives in enumerate(reps):
        for asset, idx in representatives.items():
            queries[asset].append((q, idx, int(scenes[q].areas[idx].argmax())))
    for g, candidates in enumerate(reps):
        ref = scenes[g]
        for asset, pos in candidates.items():
            for neg in candidates.values():
                if pos == neg or ref.categories[pos] != ref.categories[neg]:
                    continue
                views = frames(ref.areas[pos], ref.areas[neg])
                if not views:
                    continue
                for q, idx, t in queries[asset]:
                    if q != g:
                        if scenes[q].categories[idx] != ref.categories[pos]:
                            raise ValueError("inconsistent asset categories")
                        yield (q, idx, t), (g, pos, neg, views)


METHODS = (
    "color",
    "mean",
    "gray",
    "contrast",
    "pattern",
    "box",
    "local_bg",
    "frame_bg",
)


def _hist(values, bins):
    count = np.bincount(values, minlength=bins)
    return np.sqrt(count / max(1, count.sum()))


def _color(rgb):
    return _hist((rgb.astype(int) // 4) @ [64, 8, 1], 512)


def _contrast(q, mask):
    # Adjacent RGB5 differences, pooled inside the mask with no orientation.
    values = []
    for axis in (0, 1):
        diff = np.abs(np.diff(q.astype(np.int16), axis=axis))
        if axis == 0:
            keep = mask[1:] & mask[:-1]
        else:
            keep = mask[:, 1:] & mask[:, :-1]
        values.append(diff[keep].max(1))
    return _hist(np.concatenate(values), 32)


def describe(frame, seg, idx, code):
    """ID + 1 addresses a single mask. Never supply IDs to a distance rule."""
    mask = seg == idx + 1
    y, x = np.nonzero(mask)
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    region = mask[box]
    q = codec.color_code(frame[box])
    levels = q[region]
    # No mixed foreground/background cells in the frozen pattern control.
    h, w = mask.shape
    inside = mask.reshape(h // 4, 4, w // 4, 4).all((1, 3))
    active = inside & (code[..., 4] > 0)
    pattern = _hist(code[..., 3][active], 256)
    bg = seg == 0
    nearby = bg & (cv2.dilate(mask.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
    return {
        "color": _color(levels),
        "mean": levels.mean(0),
        "gray": _hist(levels.sum(1).astype(int) // 12, 8),
        "contrast": _contrast(q, region),
        "pattern": pattern,
        "box": _color(q.reshape(-1, 3)),
        "local_bg": _color(codec.color_code(frame[nearby])),
        "frame_bg": _color(codec.color_code(frame[bg])),
    }


def compare(anchor, positive, negative):
    """Keep scores only for references with both candidates supported."""
    result = []
    for method in METHODS:
        a, b, c = anchor[method], positive[method], negative[method]
        if method == "mean":
            result.append((-np.linalg.norm(a - b), -np.linalg.norm(a - c)))
        elif not a.any() or not b.any() or not c.any():
            result.append((-np.inf, -np.inf))
        else:
            result.append((a @ b, a @ c))
    return np.array(result)


def choices(scores):
    """Return one point for the true asset, half on ties or no evidence."""
    a, b = scores.T
    tied = np.isclose(a, b, atol=1e-10, rtol=0)
    return np.where(tied, 0.5, (a > b).astype(float))


def summarize(asset, category, points):
    """Pool trials within query asset first. Never bootstrap individual frames."""
    ids, mapping = np.unique(asset, return_inverse=True)
    sizes = np.bincount(mapping)
    rates = np.stack(
        [np.bincount(mapping, weights=row) / sizes for row in points.T], axis=1
    )
    cats = np.array([category[i] for i in ids])
    accuracy = rates.mean(0)
    wins = (points == 1).sum(0)
    ties = (points == 0.5).sum(0)
    result = {
        "assets": len(ids),
        "trials": len(points),
        "methods": {},
        "by_category": {},
        "by_asset": {},
    }
    rng = np.random.default_rng(4408)
    delta = rates[:, 0] - rates[:, 1]
    interval = np.percentile(
        rng.choice(delta, size=(10000, len(delta))).mean(1), [2.5, 97.5]
    )
    result["color_minus_mean"] = {
        "paired": float(delta.mean()),
        "asset_interval": interval.tolist(),
        "asset_wins": int((delta > 0).sum()),
        "asset_losses": int((delta < 0).sum()),
    }
    for i, name in enumerate(METHODS):
        result["methods"][name] = {
            "accuracy": float(accuracy[i]),
            "wins": int(wins[i]),
            "ties": int(ties[i]),
            "losses": int(len(points) - wins[i] - ties[i]),
        }
    for k in np.unique(cats):
        result["by_category"][str(k)] = {
            "assets": int((cats == k).sum()),
            "trials": int(sizes[cats == k].sum()),
            "accuracy": rates[cats == k].mean(0).tolist(),
        }
    for i, idx in enumerate(ids):
        result["by_asset"][str(idx)] = [int(sizes[i]), *rates[i].tolist()]
    return result


def evaluate(scenes, book):
    if len({s.name for s in scenes}) != len(scenes):
        raise ValueError("repeated scene")
    labels = {a: k for s in scenes for a, k in zip(s.assets, s.categories, strict=True)}
    assets = sorted(labels)
    index = {a: i for i, a in enumerate(assets)}
    category = np.array([labels[a] for a in assets])
    cases = list(episodes(scenes))
    required = defaultdict(set)
    for (q, idx, t), (g, i, j, views) in cases:
        required[q, t].add(idx)
        for v in views:
            required[g, v].update([i, j])
    cache = {}
    for (s, t), instances in required.items():
        frame = scenes[s].rgb[t]
        code = codec.encode(frame[None], book)[0]
        for idx in instances:
            cache[s, idx, t] = describe(frame, scenes[s].segmentation[t], idx, code)
    trials = []
    single = []
    multiple = []
    same_color = []
    same_area = []
    use3 = []
    supported = []
    identities = []
    for (q, idx, t), (g, i, j, views) in cases:
        scores = np.stack(
            [compare(cache[q, idx, t], cache[g, i, v], cache[g, j, v]) for v in views]
        )
        first = choices(scores[0])
        best = choices(scores.max(0))
        supported.append(np.isfinite(scores[0, :, 0]))
        single.append(first)
        multiple.append(best)
        same_color.append(abs(scores[0, 1, 0] - scores[0, 1, 1]) <= 1)
        area = scenes[g].areas[[i, j], views[0]]
        same_area.append(area.max() <= 1.25 * area.min())
        use3.append(len(views) == 3)
        identities.append(index[scenes[q].assets[idx]])
        trials.append(
            [
                q,
                idx,
                t,
                g,
                i,
                j,
                views,
                "".join(str(int(v * 2)) for v in first),
                "".join(str(int(v * 2)) for v in best),
            ]
        )
    seen = Counter(a for s in scenes for a in set(s.assets))
    eligible = Counter(a for s in scenes for a in s.representatives())
    ids = np.array(identities)
    single = np.array(single)
    multiple = np.array(multiple)
    result = {
        "methods": METHODS,
        "chance": 0.5,
        "min_visible_pixels": MIN_PIXELS,
        "assets": assets,
        "category": category.tolist(),
        "scenes": [[s.name, [index[a] for a in s.assets]] for s in scenes],
        "repeated_ids": sum(c > 1 for c in seen.values()),
        "repeated_eligible_ids": sum(c > 1 for c in eligible.values()),
        "query_scenes": len({q for (q, _, _), _ in cases}),
        "reference_scenes": len({g for _, (g, _, _, _) in cases}),
        "supported_trials": np.sum(supported, axis=0).tolist(),
        "all": summarize(ids, category, single),
        "trace_fields": [
            "query_scene",
            "instance",
            "view",
            "reference_scene",
            "positive",
            "negative",
            "shared_views",
            "single",
            "best_available",
        ],
        "trace_format": "0-based indices. Scores are per-method characters in methods order. 0 loss, 1 tie, 2 win.",
        "trials": trials,
    }
    for key, mask, score in (
        ("close_mean", same_color, single),
        ("close_area", same_area, single),
        ("three_single", use3, single),
        ("three_best", use3, multiple),
    ):
        if any(mask):
            result[key] = summarize(ids[mask], category, score[mask])
    return result


def main():
    cv2.setNumThreads(1)
    shards = range(5)
    scenes = [s for shard in shards for s in read(shard)]
    p = Path("run/book.npy")
    result = evaluate(scenes, np.load(p))
    result["book_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    result["shards"] = {
        source.name("test", s): source.SHA256[source.name("test", s)] for s in shards
    }
    Path("run/motion_instances.json").write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    )
    for key in ("all", "close_mean", "close_area", "three_single", "three_best"):
        subset = result[key]
        print(
            key,
            subset["assets"],
            subset["trials"],
            subset["color_minus_mean"],
            {m: round(d["accuracy"], 4) for m, d in subset["methods"].items()},
        )


if __name__ == "__main__":
    main()
