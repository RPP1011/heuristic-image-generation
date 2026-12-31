"""Fixed sketch reader. See SCORE.md for the precommitted protocol."""

import hashlib
import json

import cv2
import numpy as np

from .fetch import CACHE, OUT, DEVELOPMENT, FRESH

WORDS = DEVELOPMENT + FRESH
SHOTS = 48
K = 3
BOOTSTRAPS = 10_000
SEED = 1729
Y, X = np.indices((128, 128), dtype=np.int32)
CELL = ((Y // 16) * 8 + X // 16) * 8


def sketch(drawing):
    """Independent human gallery rasterization in the native coordinate frame."""
    page = np.full((256, 256), 255, np.uint8)
    for stroke in drawing:
        pts = np.array(stroke, dtype=np.int32).T.copy()
        if len(pts) == 1:
            cv2.circle(page, tuple(pts[0]), 2, 0, -1)
        else:
            cv2.polylines(page, [pts], False, 0, 4)
    return cv2.resize(page, (128, 128), interpolation=cv2.INTER_AREA)


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def features(image):
    """No label, metadata or scene information enters the descriptor."""
    if image.shape != (128, 128) or image.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale rasters of shape (128,128)")
    ink = (255 - image).astype(np.float32) / 255
    ink = cv2.GaussianBlur(ink, (0, 0), 1.5)
    pooled = cv2.resize(ink, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    dx = cv2.Sobel(ink, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(ink, cv2.CV_32F, 0, 1)
    mag, angle = cv2.cartToPolar(dx, dy)
    angle *= 8 / np.pi
    lower = angle.astype(np.int32)
    fraction = angle - lower
    hist = np.zeros(512)
    for offset, weight in [(0, 1 - fraction), (1, fraction)]:
        indices = CELL + (lower + offset) % 8
        hist += np.bincount(indices.ravel(), (mag * weight).ravel(), minlength=512)
    blocks = [unit(np.sqrt(v)) for v in (pooled, hist)]
    return unit(np.concatenate(blocks)).astype(np.float32)


def gallery(path):
    data = json.loads(path.read_text())
    if set(data) != set(WORDS) or any(len(drawings) != SHOTS for drawings in data.values()):
        raise ValueError(f"Expected exactly {SHOTS} sketches for each noun in {path}")
    return np.asarray([[features(sketch(d)) for d in data[word]] for word in WORDS])


def classify(queries, examples):
    """Each row scores all candidate labels before the target is supplied."""
    classes, shots, width = examples.shape
    scores = []
    for start in range(0, len(queries), 128):
        similarities = queries[start:start + 128] @ examples.reshape(-1, width).T
        grouped = similarities.reshape(-1, classes, shots)
        scores.append(np.partition(grouped, -K, axis=2)[:, :, -K:].mean(axis=2))
    return np.concatenate(scores)


def grade(scores, targets):
    true = scores[np.arange(len(scores)), targets, None]
    better = (scores > true).sum(axis=1)
    equal = (scores == true).sum(axis=1)
    credits = [np.clip((k - better) / equal, 0, 1) for k in (1, 5)]
    return np.column_stack(credits), better + (equal + 1) / 2


def rounded(x):
    return round(float(x), 7)


def rankings(scores, ranks):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    return [dict(rank=float(ranks[i]), target_score=rounded(scores[i, i]),
                 top5=[WORDS[j] for j in order[i]]) for i in range(len(scores))]


def interval(point, boot):
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return {metric: dict(estimate=rounded(point[k]), ci95=[rounded(low[k]), rounded(high[k])])
            for k, metric in enumerate(("top1", "top5"))}


def summarize(credits, subset, rng):
    draws = rng.choice(subset, (BOOTSTRAPS, len(subset)))
    points = {name: values[subset].mean(axis=0) for name, values in credits.items()}
    boot = {name: values[draws].mean(axis=1) for name, values in credits.items()}
    methods = {name: interval(points[name], boot[name]) for name in credits}
    pairs = []
    for i, a in enumerate(credits):
        for b in list(credits)[:i]:
            gap = interval(points[a] - points[b], boot[a] - boot[b])
            pairs.append(dict(left=a, right=b, left_minus_right=gap))
    return dict(nouns=len(subset), methods=methods, pairs=pairs)


def run():
    cv2.setNumThreads(1)
    train, test, renders = [CACHE / f for f in ("train.json", "test.json", "renders.npz")]
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (train, test, renders)}
    fit = gallery(train)
    fresh = gallery(test)
    queries = {"first_fit": fit[:, 0]}
    with np.load(renders, allow_pickle=False) as archive:
        if archive["words"].tolist() != WORDS:
            raise ValueError("Render archive vocabulary or order does not match the frozen list")
        for name in sorted(set(archive.files) - {"words"}):
            if name in {"first_fit", "human_calibration", "chance"}:
                raise ValueError(f"Method name reserved for a control: {name}")
            images = archive[name]
            if images.shape != (len(WORDS), 128, 128):
                raise ValueError(f"Unexpected raster count or shape for {name}")
            queries[name] = np.stack([features(im) for im in images])

    ids = np.arange(len(WORDS))
    scores = classify(fresh.reshape(-1, fresh.shape[-1]), fit)
    human, _ = grade(scores, ids.repeat(SHOTS))
    credits = dict(chance=np.tile(np.array([1, 5]) / len(WORDS), (len(WORDS), 1)),
                   human_calibration=human.reshape(len(WORDS), SHOTS, 2).mean(axis=1))
    details = {}
    for name, vectors in queries.items():
        scores = classify(vectors, fresh)
        credits[name], ranks = grade(scores, ids)
        details[name] = rankings(scores, ranks)
    per_word = {}
    for i, word in enumerate(WORDS):
        record = {}
        for name, values in credits.items():
            if name == "chance":
                continue
            record[name] = dict(top1=rounded(values[i, 0]), top5=rounded(values[i, 1]))
            if name in details:
                record[name].update(details[name][i])
        per_word[word] = record

    rng = np.random.default_rng(SEED)
    split_ids = dict(development=ids[:len(DEVELOPMENT)], fresh=ids[len(DEVELOPMENT):], all=ids)
    splits = {key: summarize(credits, subset, rng) for key, subset in split_ids.items()}
    result = dict(input_sha256=source, candidates=len(WORDS), shots=SHOTS, nearest=K,
                  bootstrap_draws=BOOTSTRAPS, bootstrap_seed=SEED, splits=splits, per_word=per_word)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "score.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    for split in splits:
        print(split, "top1/top5", {n: [v[k]["estimate"] for k in ("top1", "top5")]
                                    for n, v in splits[split]["methods"].items()})


if __name__ == "__main__":
    run()
