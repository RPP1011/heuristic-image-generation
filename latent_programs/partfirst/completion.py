"""Exploratory masked-stroke completion. The predictors only see visible paths."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

CACHE = Path("cache/partfirst")
OUT = Path("run/partfirst")
METHODS = ("adaptive", "fixed", "uniform", "global", "anchor", "retrieval", "exchanged")
cv2.setNumThreads(1)


def hide_index(split, noun, row, n):
    key = f"completion-v1|{split}|{noun}|{row}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % n


def survivors(drawing, hidden):
    # Do not even parse the omitted geometry. Remove any clue to the gap.
    kept = [np.asarray(s, float).T for i, s in enumerate(drawing) if i != hidden]
    return sorted(kept, key=lambda curve: tuple(curve.ravel()))


def frame(lines):
    points = np.concatenate(lines)
    lo, hi = points.min(0), points.max(0)
    span = max(hi - lo)
    if span == 0:
        return None
    return (hi + lo) / 2, 224.0 / span


def sample(xy):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    grid = np.linspace(0, arc[-1], 48)
    return np.stack([np.interp(grid, arc, col) for col in xy.T], axis=1)


def proximity(a, b):
    d = cdist(a, b, "sqeuclidean")
    return float((np.exp(-d.min(1) / 512).mean() + np.exp(-d.min(0) / 512).mean()) / 2)


def descriptor(lines):
    # Arc-length means avoid favoring densely digitized segments.
    curves = np.stack([sample(x) for x in lines])
    center = curves.mean(1)
    delta = curves - center[:, None]
    spread = delta.std(axis=1)
    covariance = np.prod(delta, axis=-1).mean(1)
    direction = covariance / (np.prod(spread, axis=1) + 80)
    lengths = np.linalg.norm(np.diff(curves, axis=1), axis=-1).sum(axis=1)
    features = np.column_stack(
        [center / 39, spread / 23, direction / 0.65, np.log(lengths + 16) / 0.9]
    )
    ink = np.ones((48, 48), np.uint8)
    for path in lines:
        points = np.rint(path * (42 / 224) + 23.5).astype("i4")
        if len(points) == 1:
            ink[tuple(points[0, ::-1])] = 0
        else:
            cv2.polylines(ink, [points], False, 0, 1)
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    mask = 1.0 - ink.astype("f")
    return features, (mask / mask.sum()).ravel(), np.exp(-(dist**2) / 18).ravel()


@dataclass
class Candidate:
    slot: int
    features: np.ndarray
    ink: np.ndarray
    support: np.ndarray
    path: np.ndarray


def variants(template):
    # Estimate translation and scale without the candidate part. Reflection
    # acts on the whole proposal, including its relationship to its context.
    for i, line in enumerate(template):
        context = template[:i] + template[i + 1 :]
        basis = frame(context) if context else None
        if basis is None:
            continue
        center, scale = basis
        for sign in (1, -1):
            gain = scale * np.array([sign, 1])
            rest = [(v - center) * gain for v in context]
            yield Candidate(i, *descriptor(rest), (sample(line) - center) * gain)


def compare(query, candidate, coverage):
    # A bounded local translation lets a part follow nearby visible strokes.
    weights = np.exp(-0.5 * cdist(query, candidate.features, "sqeuclidean"))
    rows, cols = linear_sum_assignment(weights, maximize=True)
    quality = weights[rows, cols]
    agreement = 2 * quality.sum() / sum(weights.shape)
    observed = query[rows, :2] * 39
    expected = candidate.features[cols, :2] * 39
    distance = np.sum((expected - candidate.path.mean(0)) ** 2, axis=1)
    local = quality * np.exp(-distance / (2 * 82**2))
    shift = local @ (observed - expected) / (0.25 + local.sum())
    shift *= min(1, 24 / max(np.linalg.norm(shift), 1e-8))
    return 0.65 * float(coverage) + 0.35 * agreement, candidate.path + shift


class Bank:
    def __init__(self, template, training=None):
        self.retrieval = training is not None
        if training is None:
            self.candidates = list(variants(template))
        else:
            self.candidates = [
                candidate for example in training for candidate in variants(example)
            ]
        if not self.candidates:
            length = [
                np.linalg.norm(np.diff(x, axis=0), axis=1).sum() for x in template
            ]
            self.slot = int(np.argmax(length))
            path = template[self.slot]
            center, scale = frame([path]) or (path[0], 1)
            self.fallback = sample((path - center) * scale)
        else:
            self.ink = np.stack([c.ink for c in self.candidates])
            self.support = np.stack([c.support for c in self.candidates])

    def proposals(self, query):
        if not self.candidates:
            return {self.slot: (0.0, self.fallback, self.fallback)}
        feat, ink, support = query
        coverage = 0.5 * (self.ink @ support + self.support @ ink)
        order = np.argsort(-coverage, kind="stable")
        if self.retrieval:
            order = order[:16]
        proposals = {}
        for i in order:
            candidate = self.candidates[i]
            value, path = compare(feat, candidate, coverage[i])
            slot = candidate.slot
            if slot not in proposals or value > proposals[slot][0]:
                proposals[slot] = (float(value), path, candidate.path)
        return proposals


def query(visible):
    center, scale = frame(visible)
    return descriptor([(v - center) * scale for v in visible])


def top(proposals):
    return max(proposals, key=lambda i: proposals[i][0])


def predict(visible, banks, fixed):
    features = query(visible)
    options = banks["adaptive"].proposals(features)
    chosen = top(options)
    output = {
        "adaptive": [options[chosen][1]],
        "global": [options[chosen][2]],
        "fixed": [options[fixed][1]],
        "uniform": [row[1] for row in options.values()],
    }
    for method in ("anchor", "retrieval", "exchanged"):
        candidates = banks[method].proposals(features)
        output[method] = [candidates[top(candidates)][1]]
    return output, chosen


def truth(visible, hidden):
    center, scale = frame(visible)
    return (sample(np.asarray(hidden, float).T) - center) * scale


def fixed_slot(noun, train, bank):
    # Select a single slot by completion on training sketches, including
    # those that helped form the prototype. Never inspect its test scores.
    scores = {}
    for row, drawing in enumerate(train):
        if len(drawing) < 2:
            continue
        index = hide_index("train", noun, row, len(drawing))
        visible = survivors(drawing, index)
        if frame(visible) is None:
            continue
        options = bank.proposals(query(visible))
        target = truth(visible, drawing[index])
        for slot, (_, path, _) in options.items():
            scores[slot] = scores.get(slot, 0.0) + proximity(path, target)
    if not scores:
        return bank.candidates[0].slot if bank.candidates else bank.slot
    return max(scores, key=scores.get)


def paths(program):
    return [np.asarray(p["points"], float) for p in program["parts"]]


def evaluate(noun, train, test, program, exchange):
    prototype = paths(program)
    pool = [[np.asarray(line, float).T for line in drawing] for drawing in train]
    anchor = [pool[program["anchor"]][p["strokes"][0]] for p in program["parts"]]
    banks = {
        "adaptive": Bank(prototype),
        "anchor": Bank(anchor),
        "retrieval": Bank(anchor, training=pool),
        "exchanged": Bank(paths(exchange)),
    }
    fixed = fixed_slot(noun, train, banks["adaptive"])
    rows = []
    exclusions = {"single": 0, "no_span": 0}
    for row, drawing in enumerate(test):
        if len(drawing) < 2:
            exclusions["single"] += 1
            continue
        index = hide_index("test", noun, row, len(drawing))
        visible = survivors(drawing, index)
        if frame(visible) is None:
            exclusions["no_span"] += 1
            continue
        proposals, chosen = predict(visible, banks, fixed)
        # No held-out coordinates are accessed until here.
        target = truth(visible, drawing[index])
        scores = [
            float(np.mean([proximity(p, target) for p in proposals[m]]))
            for m in METHODS
        ]
        rows.append((row, index, chosen, *scores))
    average = np.mean(np.array(rows)[:, 3:], axis=0) if rows else None
    return {
        "slots": len(prototype),
        "unmatched_fallback": not banks["adaptive"].candidates,
        "fixed_slot": fixed,
        "eligible": len(rows),
        "excluded": exclusions,
        "scores": dict(zip(METHODS, average)) if rows else None,
        "rows": [[*r[:3], *[round(v, 6) for v in r[3:]]] for r in rows],
    }


def summarize(rows, rng):
    matrix = np.array(
        [[r["scores"][k] for k in METHODS] for r in rows.values() if r["scores"]]
    )
    ids = rng.integers(0, len(matrix), size=(10000, len(matrix)))
    draws = matrix[ids].mean(axis=1)

    def ci(value, boots):
        return {
            "mean": float(value.mean()),
            "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)),
        }

    return {
        "nouns": len(matrix),
        "missing": [word for word, r in rows.items() if r["scores"] is None],
        "fallback": [word for word, r in rows.items() if r["unmatched_fallback"]],
        "eligible": sum(r["eligible"] for r in rows.values()),
        "excluded": {
            key: sum(r["excluded"][key] for r in rows.values())
            for key in ("single", "no_span")
        },
        "score": {k: ci(matrix[:, j], draws[:, j]) for j, k in enumerate(METHODS)},
        "adaptive_minus": {
            k: ci(matrix[:, 0] - matrix[:, j], draws[:, 0] - draws[:, j])
            for j, k in enumerate(METHODS)
            if j
        },
    }


def run():
    files = {
        "train": CACHE / "train.json",
        "test": CACHE / "test.json",
        "programs": OUT / "strokes.json",
        "protocol": Path("partfirst/COMPLETION.md"),
    }
    report = {
        "sha256": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()
        },
        "columns": ["row", "hidden", "chosen", *METHODS],
    }
    train, test, programs = [
        json.loads(files[k].read_bytes()) for k in ("train", "test", "programs")
    ]
    source = json.loads((OUT / "sources.json").read_bytes())
    rng = np.random.default_rng(81723)
    for panel in ("dev", "fresh"):
        names = source[panel]
        rows = {}
        for i, noun in enumerate(names):
            assert len(train[noun]) == len(test[noun]) == 48
            rows[noun] = evaluate(
                noun,
                train[noun],
                test[noun],
                programs[noun],
                programs[names[(i + 1) % len(names)]],
            )
            if i % 8 == 7:
                print(panel, i + 1, flush=True)
        report[panel] = summarize(rows, rng)
        report[panel]["per_noun"] = rows
    (OUT / "completion.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    run()
