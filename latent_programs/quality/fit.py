"""Fit joint shape, shading and detail statistics from independent pointed views."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from assemblies.relations import dictionary

from .data import BASE, CACHE, OUT, episodes, targets

SIDE = 192
N = SIDE // 4
XY = np.stack(
    np.meshgrid(np.arange(SIDE, dtype="f"), np.arange(SIDE, dtype="f")), axis=-1
)


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def box(image, pt):
    # Initialize from one timed click. No annotation masks or external detectors.
    h, w = image.shape[:2]
    d = min(h, w)
    y, x = np.indices((h, w))
    r = np.hypot(x - pt[0], y - pt[1]) / d
    mask = np.where(r < 0.33, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
    mask[[0, -1]] = mask[:, [0, -1]] = cv2.GC_BGD
    mask[r < 0.036] = cv2.GC_FGD
    if np.sum(mask == cv2.GC_BGD) > 10 and np.sum(mask == cv2.GC_FGD) > 1:
        bg, fg = np.zeros((2, 1, 65), float)
        cv2.grabCut(image, mask, None, bg, fg, 2, cv2.GC_INIT_WITH_MASK)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask & 1)
    k = labels[pt[1], pt[0]]
    if k == 0 or stats[k, 4] < d * d * 0.025:
        return np.clip(1.8 - r * 3.3, 0, 1).astype("f"), pt, d * 0.59, 0.0
    x, y, w, h, count = stats[k]
    center = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    shape = (labels == k).astype("f")
    fraction = count / (w * h)
    edge = cv2.dilate(shape, np.ones((5, 5), "uint8")) - shape
    delta = np.linalg.norm(image[shape > 0].mean(0) - image[edge > 0].mean(0))
    salience = 0.35 * fraction + 0.65 * min(1.0, delta / 100)
    return blur(shape, 1.1), center, max(w, h), salience


def view(record):
    score, uid, x, y = record
    im = cv2.imread(str(CACHE / (uid + ".jpg")))[:, :, ::-1].copy()
    h, w = im.shape[:2]
    r = 128 / max(w, h)
    low = cv2.resize(im, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
    xy = np.array([x + 0.5, y + 0.5]) / 32
    point = np.minimum(
        (xy * low.shape[1::-1]).astype(int), np.array(low.shape[1::-1]) - 1
    )
    cv2.setRNGSeed(int(uid) % 2147483647)
    support, obj, d, quality = box(low, point)
    size = min(h, w, max(0.54 * min(h, w), d / r * 1.42))
    center = (0.85 * obj + 0.15 * point + 0.5) / r
    start = (center - size / 2).round().clip(0, np.array([w, h]) - size).astype(int)
    q = int(size)
    a, b = start
    rgb = cv2.resize(
        im[b : b + q, a : a + q], (SIDE, SIDE), interpolation=cv2.INTER_AREA
    )
    mask = cv2.remap(
        support,
        ((XY + 0.5) * size / SIDE + start).astype("f") * r - 0.5,
        None,
        cv2.INTER_LINEAR,
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    # Group similar silhouettes and relative luminance under reflection.
    small = cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(mask, (12, 12), interpolation=cv2.INTER_AREA)
    desc = np.stack(
        [(small - small.mean()) / max(10, small.std()), 2 * coarse - 1], axis=2
    )
    return (
        score + 0.85 * quality + 0.25 * min(gray.std() / 55, 1),
        uid,
        rgb,
        mask,
        desc,
    )


def groups(records):
    samples = [view(r) for r in sorted(records, reverse=True)[:12]]
    strengths = np.array([s[0] for s in samples])
    desc = np.stack([s[-1] for s in samples])
    cost = lambda other: np.mean(abs(desc[:, None] - other[None]), axis=(2, 3, 4))
    same, opposite = cost(desc), cost(desc[:, :, ::-1])
    distance = np.minimum(same, opposite)
    np.fill_diagonal(distance, np.inf)
    focus = strengths - 0.85 * np.sort(distance, axis=1)[:, :2].mean(1)
    for _ in range(2):
        i = int(focus.argmax())
        rank = strengths - 0.4 * (strengths - focus) - 1.65 * distance[i]
        companions = np.argsort(-rank)[:2]
        ids = [i, *companions]
        assert len(set(ids)) == 3
        crop = []
        for j in ids:
            _, uid, image, mask, _ = samples[j]
            flip = opposite[i, j] < same[i, j]
            sl = slice(None, None, -1 if flip else 1)
            crop.append((uid, image[:, sl].copy(), mask[:, sl].copy()))
        yield crop
        focus[i] = -100
        focus[companions] -= 2.0


def register(samples):
    # Project all three views into a common intermediate coordinate system.
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(0)

    def mono(im):
        return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)

    ref = mono(samples[0][1])
    moves = [np.zeros_like(XY)]
    for _, image, _ in samples[1:]:
        d = flow.calc(ref, mono(image), None)
        d *= np.minimum(
            1, 30 / np.maximum(0.01, np.linalg.norm(d, axis=-1, keepdims=True))
        )
        moves.append(blur(d, 1.8))
    # Shift away from the coordinate system of any one teaching view.
    drift = blur((moves[1] + moves[2]) / 3, 4)
    registered = []
    for d, (_, im, mask) in zip(moves, samples, strict=True):

        def warp(field, d=d):
            return cv2.remap(
                field.astype("f"),
                XY + d - drift,
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )

        registered.append((warp(im), warp(mask)))
    return np.stack([x for x, _ in registered]), np.stack([x for _, x in registered])


def combine(views, masks):
    # Pool low-frequency color separately from local detail. Rescale the
    # contrast of a band to correct for cancellation between unrelated phases.
    weights = np.array([0.48, 0.3, 0.22], dtype="f")

    def mean(x):
        return np.einsum("i,i...->...", weights, x)

    smooth = np.stack([blur(x, 5.5) for x in views])
    dc = mean(smooth)
    mu = dc.mean((0, 1))
    contrast = mean(smooth.std((1, 2)))
    amp = np.clip(contrast / np.maximum(dc.std((0, 1)), 8), 1, 1.55)
    image = mu + (dc - mu) * amp
    for scale in [1.45, 0]:
        finer = np.stack([blur(x, scale) for x in views]) if scale else views
        residual = finer - smooth
        avg = mean(residual)
        power = blur(mean(np.square(residual)).mean(2), 3)
        combined = blur(np.square(avg).mean(2), 3)
        gain = np.sqrt((power + 5) / (combined + 5)).clip(0.85, 1.85)
        image += avg * gain[..., None]
        smooth = finer
    # Local dispersion of the estimated color is a sampling coordinate.
    variance = mean((views - mean(views)) ** 2).mean(2)
    return image.clip(0, 255), mean(masks), np.sqrt(variance)


def encode(image, support, variation):
    # Same dictionary of temporal motifs and pairwise offsets as discovery.
    from discovery import learn

    with np.load(BASE / "neighbors.npz") as f:
        links = f["part"].reshape(64, 8, 64)
    params = learn.quantize(image, support, links, dictionary())
    sigma = (
        np.rint(variation.reshape(N, 4, N, 4).mean((1, 3)) / 3)
        .clip(0, 31)
        .astype("int8")
    )
    return np.concatenate([params, sigma[..., None]], axis=-1)


def learn_one(item):
    word, records = item
    cv2.setNumThreads(1)
    modes = []
    audits = []
    for group in groups(records):
        views, support = register(group)
        image, alpha, variation = combine(views, support)
        encoded = encode(image, alpha, variation)
        modes.append(encoded)
        audits.append(
            {
                "sources": [x[0] for x in group],
                "mean_rgb_error_to_aligned_inputs": abs(image - views)
                .mean((1, 2, 3))
                .round(3)
                .tolist(),
                "support": round(float(alpha.mean()), 4),
            }
        )
    return word, np.stack(modes), audits


def fit(pool, episodes, words, phase):
    names = sorted(words)
    assert all(len(episodes[w]) >= 4 for w in names)
    weights = []
    audit = {}
    for w, params, records in pool.map(learn_one, [(w, episodes[w]) for w in names]):
        weights.append(params)
        audit[w] = records
    np.savez_compressed(OUT / (phase + ".npz"), words=names, params=weights)
    (OUT / (phase + "-sources.json")).write_text(json.dumps(audit, indent=1) + "\n")


def hashes():
    files = [
        OUT / "base.npz",
        BASE / "neighbors.npz",
        BASE / "spatial.json",
        BASE.parent / "assemblies/trained.json",
        BASE.parent / "book.npy",
    ]
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base, novel = episodes()
    with ProcessPoolExecutor(max_workers=3) as pool:
        fit(pool, base, targets()["words"], "base")
        before = hashes()
        fit(pool, novel, list(novel), "lessons")
        assert hashes() == before
    (OUT / "retention.json").write_text(
        json.dumps({"before": before, "after": hashes()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
