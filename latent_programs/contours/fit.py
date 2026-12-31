"""Align repeated silhouettes, appearance bands and scene context using RGB alone."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from assemblies.relations import dictionary
from discovery.learn import quantize
from quality.data import BASE
from quality.data import CACHE as PHOTOS
from quality.fit import SIDE, XY, blur, encode

from .episodes import episodes
from .stage import OUT
from .support import estimate, preview

MASS = np.float32([0.48, 0.3, 0.22])


def average(x):
    return np.einsum("i,i...->...", MASS, x)


def reduce_to(im, n):
    return cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)


def distance(mask):
    inside = (mask >= 0.5).astype("uint8")
    return cv2.distanceTransform(inside, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - inside, cv2.DIST_L2, 5
    )


@dataclass
class View:
    uid: str
    score: float
    desc: np.ndarray
    rgb: np.ndarray
    sdf: np.ndarray
    context: np.ndarray


def sampling_grid(mask):
    """Source preview coordinates at each canonical sample, in pixel edge units."""
    inside = (mask >= 0.5).astype("uint8")
    h, w = mask.shape
    x, y, a, b = cv2.boundingRect(inside)
    assert a and b
    d = max(a, b, min(h, w) * 0.22) * 1.16
    center = np.float32([x + a / 2, y + b / 2])
    xy = (XY + 0.5 - SIDE / 2) * (d / SIDE) + center
    return inside, (x, y, a, b), xy


def view(record, segment=estimate):
    uid, event = record
    full = cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy()
    small = preview(full)
    mask = segment(small, event)
    h, w = mask.shape
    inside, (x, y, a, b), xy = sampling_grid(mask)
    coords = xy * np.float32(full.shape[1::-1]) / np.float32([w, h]) - 0.5
    rgb = cv2.remap(
        full, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    support = cv2.remap(mask, xy - 0.5, None, cv2.INTER_LINEAR)
    sdf = distance(support)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    # Estimate how much evidence there is for an unclipped, salient contour.
    rim = cv2.dilate(inside, np.ones((5, 5), "uint8")) > inside
    delta = np.linalg.norm(small[inside > 0].mean(0) - small[rim].mean(0))
    margins = min(x, y, w - x - a, h - y - b)
    quality = (
        0.6 * min(1, delta / 90)
        + 0.35 * min(1, gray.std() / 52)
        + 0.55 * min(1, np.sqrt(inside.mean()) / 0.43)
        - 0.52 * (margins <= 1)
    )
    # Compare shape and relative light, allowing a horizontal reflection.
    light = reduce_to(gray, 16)
    relative = (light - light.mean()) / max(12, light.std())
    desc = np.stack(
        [np.tanh(reduce_to(sdf, 16) / 19), 0.48 * relative, reduce_to(support, 16)],
        axis=2,
    )
    # Exclude the proposed subject in full-frame context statistics. No
    # source offset, inpainted frame or per-view field is saved in W.
    away = cv2.dilate(inside, np.ones((5, 5), "uint8"))
    if away.all():
        away = inside
    context = cv2.inpaint(small, away, 3, cv2.INPAINT_TELEA)
    return View(
        uid,
        float(0.69 * event[1] + quality),
        desc,
        rgb,
        sdf,
        cv2.resize(context, (128, 128)).astype("f"),
    )


def neighborhoods(records, segment=estimate):
    candidates = sorted(records, key=lambda x: (-x[1][1], x[0]))[:20]
    views = [view(item, segment) for item in candidates]
    yield from group_views(views)


def group_views(views):
    desc = np.stack([x.desc for x in views])
    scores = np.array([x.score for x in views])

    def error(other):
        return abs(desc[:, None] - other[None]).mean((2, 3, 4))

    same, opposite = error(desc), error(desc[:, :, ::-1])
    cost = np.minimum(same, opposite)
    np.fill_diagonal(cost, np.inf)
    rank = scores - 2.6 * np.sort(cost, axis=1)[:, :2].mean(1)
    for _ in range(min(6, len(views))):
        i = int(rank.argmax())
        nearest = np.argsort(cost[i] - 0.11 * scores)[:2]
        indices = [i, *nearest]
        assert len(set(indices)) == 3
        yield [(views[j], bool(opposite[i, j] < same[i, j])) for j in indices]
        rank[i] = -np.inf
        rank[nearest] -= 0.22


def register(group, *, return_maps=False):
    rgb, sdf, context = [], [], []
    for sample, mirror in group:
        step = -1 if mirror else 1
        rgb.append(sample.rgb[:, ::step].copy())
        sdf.append(sample.sdf[:, ::step].copy())
        context.append(sample.context[:, ::step].copy())
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(0)
    guides = []
    for im, d in zip(rgb, sdf, strict=True):
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f")
        texture = (gray - gray.mean()) / max(12, gray.std())
        guides.append(
            (125 + 83 * np.tanh(d / 12) + 21 * texture).clip(0, 255).astype("uint8")
        )
    moves = [np.zeros_like(XY)]
    for guide in guides[1:]:
        move = flow.calc(guides[0], guide, None)
        move *= np.minimum(
            1, 26 / np.maximum(0.01, np.linalg.norm(move, axis=2, keepdims=True))
        )
        moves.append(blur(move, 2.1))
    drift = blur(average(moves), 3)

    def warp(fields):
        return np.stack(
            [
                cv2.remap(
                    v.astype("f"),
                    XY + m - drift,
                    None,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                for v, m in zip(fields, moves, strict=True)
            ]
        )

    aligned = warp(rgb), warp(sdf), np.stack(context)
    if return_maps:
        return aligned, np.stack([XY + move - drift for move in moves])
    return aligned


def bands(views, gate):
    # Fit a common color field, then add pooled signed detail. The same
    # confidence applies across channels, and changes slowly in space.
    coarse = np.stack([blur(x, 5) for x in views])
    field = average(coarse)
    mu = field.mean((0, 1))
    scale = average(coarse.std((1, 2))) / np.maximum(10, field.std((0, 1)))
    field = (field - mu) * scale.clip(1, 1.52) + mu
    for step in [1.3, 0]:
        fine = np.stack([blur(x, step) for x in views]) if step else views
        edges = fine - coarse
        energy = np.stack([blur(np.square(e).mean(2), 4) for e in edges])
        # Suppress double edges from weak or mismatched views without
        # letting one image supply the complete signal.
        votes = (energy + 10) ** 0.65 * gate * MASS[:, None, None]
        share = 0.59 * votes / votes.sum(0) + 0.41 * MASS[:, None, None]
        detail = (edges * share[..., None]).sum(0)
        power = blur(np.square(detail).mean(2), 3)
        gain = np.sqrt((average(energy) + 6) / (power + 6)).clip(0.86, 1.6)
        field += gain[..., None] * detail
        coarse = fine
    return field.clip(0, 255)


def pool(group):
    views, signed, outside = register(group)
    # Trim contributions far from the common boundary. The estimate
    # interpolates independent contours and can change topology.
    dist = average(signed.clip(-13, 13))
    support = np.clip(0.5 + dist / 4, 0, 1)
    assert (support >= 0.5).any()
    gate = 0.09 + 0.91 / (1 + ((signed.clip(-13, 13) - dist) / 9) ** 2)
    image = bands(views, gate)
    variation = np.sqrt(average((views - average(views)) ** 2).mean(2))
    params = encode(image, support, variation)
    field = bands(outside, 1.0)
    with np.load(BASE / "neighbors.npz") as f:
        links = f["part"].reshape(64, 8, 64)
    context = quantize(field, np.ones((128, 128), "f"), links, dictionary())
    errors = abs(image - views).mean(3)
    record = {
        "sources": [v.uid for v, _ in group],
        "mirror": [flip for _, flip in group],
        "foreground_mae_to_registered_rgb": np.round(
            errors[:, support >= 0.5].mean(1).astype(float), 3
        ).tolist(),
        "area": round(float(support.mean()), 5),
    }
    return params, context, record


def fit_term(item):
    word, records = item
    cv2.setNumThreads(1)
    return word, [pool(group) for group in neighborhoods(records)]


def fit(phase, filename):
    data = episodes(phase)
    words, params, contexts, audit = [], [], [], {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w, results in pool.map(fit_term, sorted(data.items())):
            audit[w] = []
            for field, ctx, record in results:
                words.append(w)
                params.append(field)
                contexts.append(ctx)
                audit[w].append(record)
            if len(audit) % 8 == 0:
                print(phase, len(audit), flush=True)
    np.savez_compressed(
        OUT / (filename + ".npz"), words=words, params=params, contexts=contexts
    )
    (OUT / (filename + "-sources.json")).write_text(json.dumps(audit, indent=1) + "\n")


def hashes():
    files = [
        OUT / "base.npz",
        OUT / "profile.json",
        BASE / "neighbors.npz",
        BASE / "spatial.json",
        BASE.parent / "assemblies/trained.json",
        BASE.parent / "book.npy",
        BASE.parent / "quality/filter/weights.json",
    ]
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


if __name__ == "__main__":
    fit("fit", "base")
    before = hashes()
    fit("lessons", "lessons")
    assert before == hashes()
    (OUT / "retention.json").write_text(
        json.dumps({"before": before, "after": hashes()}, indent=1) + "\n"
    )
