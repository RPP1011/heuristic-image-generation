"""Use cross-view motion affinity to bind local material and geometry controls."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from assemblies.relations import dictionary
from contours.episodes import episodes
from contours.fit import MASS, average, bands, neighborhoods, register
from contours.fit import hashes as earlier_hashes
from contours.fit import view as old_view
from discovery.learn import quantize
from quality.data import BASE
from quality.fit import N, blur, encode

from .data import OUT
from .features import describe, pair_features, response
from .support import model, propose


def view(record):
    return old_view(record, propose)


def adjacencies(inside):
    ids = np.arange(N * N).reshape(N, N)
    edges = []
    for src, dst in [(ids[:, :-1], ids[:, 1:]), (ids[:-1], ids[1:])]:
        take = inside.ravel()[src] & inside.ravel()[dst]
        edges.append(np.column_stack([src[take], dst[take]]))
    return np.vstack(edges)


def regions(views, alpha, *, boundary=None):
    # The same local bond is rated in each of the independent observations.
    coverage = alpha.reshape(N, 4, N, 4).mean((1, 3))
    inside = np.rint(31 * coverage) > 0
    edges = adjacencies(inside)
    u, v = edges.T
    grid = (np.indices((N, N))[::-1].reshape(2, -1).T * 4 + 2).astype("i4")
    costs = []
    for im in views:
        field = describe(im.round().clip(0, 255).astype("uint8"))
        prediction = response(pair_features(field, grid[u], grid[v]), model()["full"])
        costs.append(-prediction)
    # Graph segmentation with a size-dependent bound on the increase
    # in within-region dissimilarity, followed by small fragment cleanup.
    values = average(costs)
    if boundary is not None:
        values += boundary(u, v)
    order = np.argsort(values, kind="stable").tolist()
    parent = list(range(N * N))
    size = [1] * (N * N)
    top = [-4.0] * (N * N)

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    links = edges.tolist()
    for sweep in range(2):
        for i in order:
            a, b = map(find, links[i])
            if a == b:
                continue
            if size[b] > size[a]:
                a, b = b, a
            cost = float(values[i])
            if sweep == 0:
                if cost > min(top[j] + 5.5 / size[j] for j in (a, b)):
                    continue
            elif size[b] >= 9:
                continue
            parent[b] = a
            size[a] += size[b]
            top[a] = max(top[a], top[b], cost)
    regions = np.zeros((N, N), dtype="uint16")
    _unique, labels = np.unique(
        [find(i) for i in np.flatnonzero(inside)], return_inverse=True
    )
    regions[inside] = labels + 1
    return regions


def material(views, signed, ids):
    # A region has one set of mixing coefficients over its whole area.
    # Favor well-supported details. Every coefficient stays positive.
    labels = ids.repeat(4, 0).repeat(4, 1)
    count = np.bincount(labels.ravel())

    def pooled(x):
        return np.array(
            [
                np.bincount(labels.ravel(), weights=p.ravel()) / np.maximum(count, 1)
                for p in x
            ]
        )

    valid = pooled(np.clip(0.5 + signed / 8, 0, 1))
    low = np.stack([blur(im, 3.8) for im in views])
    edge = views - low
    energy = pooled((edge**2).mean(3))
    trust = MASS[:, None] ** 1.7 * (0.12 + 0.88 * valid) * (energy + 12) ** 0.35
    shares = 0.3 * MASS[:, None] + 0.7 * trust / trust.sum(0)
    # Feather parameter transitions without cutting out patches.
    weight = np.stack([blur(s[labels].astype("f"), 1.75) for s in shares])
    coarse = (weight[..., None] * low).sum(0)
    # Penalize secondary edges whose sign conflicts with local consensus.
    detail = (weight[..., None] * edge).sum(0)
    align = np.tanh((edge.mean(3) * detail.mean(2)) / 100)
    votes = weight * (1 + 0.45 * align)
    detail = (edge * votes[..., None]).sum(0) / votes.sum(0)[..., None]
    gain = np.sqrt(
        (average(energy) + 8) / (pooled((detail[None] ** 2).mean(3))[0] + 8)
    ).clip(0.95, 1.6)
    light = coarse.mean((0, 1))
    image = (
        light
        + 1.10 * (coarse - light)
        + detail * blur(gain[labels].astype("f"), 2)[..., None]
    )
    return image.clip(0, 255).astype("f"), shares[:, 1:]


def pool(group, registration=register, *, surface=material, binding=regions):
    views, signed, outside = registration(group)
    distance = average(signed.clip(-13, 13))
    alpha = np.clip(0.5 + distance / 4, 0, 1)
    assert (alpha >= 0.5).any()
    ids = binding(views, alpha)
    image, shares = surface(views, signed, ids)
    variation = np.sqrt(average((views - average(views)) ** 2).mean(2))
    params = encode(image, alpha, variation)
    assert np.array_equal(ids > 0, params[..., 7] > 0)
    field = bands(outside, 1.0)
    with np.load(BASE / "neighbors.npz") as f:
        links = f["part"].reshape(64, 8, 64)
    context = quantize(field, np.ones((128, 128), "f"), links, dictionary())
    info = {
        "sources": [v.uid for v, _ in group],
        "mirror": [flip for _, flip in group],
        "regions": int(ids.max()),
        "area": float(alpha.mean()),
        "min_weight": float(shares.min()),
        "max_weight": float(shares.max()),
    }
    return params, context, ids, info


def fit_term(item):
    cv2.setNumThreads(1)
    word, records = item
    return word, [pool(group) for group in neighborhoods(records, propose)]


def fit(phase, name, out=OUT, learner=fit_term):
    fit_groups(episodes(phase), name, out, learner)


def fit_groups(data, name, out, learner):
    words, params, contexts, bindings, audit = [], [], [], [], {}
    with ProcessPoolExecutor(max_workers=3) as workers:
        for word, batches in workers.map(learner, sorted(data.items())):
            audit[word] = []
            for state, ctx, ids, row in batches:
                words.append(word)
                params.append(state)
                contexts.append(ctx)
                bindings.append(ids)
                audit[word].append(row)
            if len(audit) % 8 == 0:
                print(name, len(audit), flush=True)
    np.savez_compressed(
        out / (name + ".npz"),
        words=words,
        params=params,
        contexts=contexts,
        bindings=bindings,
    )
    (out / (name + "-sources.json")).write_text(json.dumps(audit, indent=1) + "\n")


def hashes():
    result = earlier_hashes()
    result.pop("run/contours/base.npz")
    for p in [OUT / "base.npz", OUT / "weights.json"]:
        result[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    fit("fit", "base")
    before = hashes()
    fit("lessons", "lessons")
    assert before == hashes()
    (OUT / "retention.json").write_text(
        json.dumps({"before": before, "after": hashes()}, indent=1) + "\n"
    )
