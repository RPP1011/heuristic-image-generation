"""Discover groups on training sources, tune on PR #1's tune queries and compare once."""

import hashlib
import json
from pathlib import Path

import numpy as np

from codec import heldout, render
from compositions import NAMES, PLACE, RADII, members, predictors, replace_group

RUN = Path("run")
CACHE = Path("cache")


def families(book):
    # Deterministic farthest-first initialization followed by Lloyd clustering.
    selected = [0]
    for _ in range(15):
        d = ((book[:, None] - book[selected]) ** 2).sum(2)
        selected.append(d.min(1).argmax())
    means = book[selected]
    for _ in range(20):
        dist = ((book[:, None] - means) ** 2).sum(2)
        labels = dist.argmin(1)
        means = np.array([book[labels == i].mean(0) for i in range(16)])
    reps = np.array(
        [np.where(labels == j, dist[:, j], np.inf).argmin() for j in range(16)]
    )
    return labels, reps


def collect(group):
    tables = np.zeros((3, 65536), np.int64)
    support = np.zeros_like(tables)
    partitions = {"test": [], "tune": []}
    fit_size = 0
    tiles = [
        members(np.flatnonzero((np.arange(1024) & (33 * r)) == 0), r) for r in RADII
    ]
    files = sorted(CACHE.glob("grid*.npz"))
    assert len(files) == 40
    for fn in files:
        with np.load(fn) as z:
            x, q, ids = z["code"], z["q"], z["source"]
        test = heldout(ids)
        for name, mask in [("test", test), ("tune", ~test)]:
            keep = mask & (q[:, 0] >= 0)
            partitions[name].append((x[keep], q[keep], ids[keep]))
        train = x[(~test) & (q[:, 0] < 0)].reshape(-1, 1024, 5)
        fit_size += len(train)
        family = group[train[..., 3]]
        active = train[..., 4] > 0
        for j, idx in enumerate(tiles):
            valid = active[:, idx].all(2)
            key = family[:, idx] @ PLACE
            tables[j] += np.bincount(key[valid], minlength=65536)
            # Count distinct source images per group, not just repeated tiles.
            unique = np.unique((key + np.arange(len(train))[:, None] * 65536)[valid])
            support[j] += np.bincount(unique % 65536, minlength=65536)
    return (
        tables,
        support,
        fit_size,
        {
            k: tuple(map(np.concatenate, zip(*v, strict=False)))
            for k, v in partitions.items()
        },
    )


def distributions(data, prior, group, tables):
    codes, q, _ids = data
    y = np.take_along_axis(codes[..., 3].reshape(len(q), -1), q, 1).ravel()
    parts = []
    for i in range(0, len(codes), 24):
        local, hand, heads, _ = predictors(
            codes[i : i + 24], q[i : i + 24], prior, group, tables
        )
        parts.append(
            np.concatenate([local[None], hand[None], heads], 0).reshape(9, -1, 256)
        )
    return y, np.concatenate(parts, axis=1)


def tune(y, p, indices):
    # Convex mixture fitted by EM using the training side only.
    obs = p[:, np.arange(len(y)), y]
    w = np.zeros(len(p))
    w[indices] = 1 / len(indices)
    for _ in range(250):
        posterior = w[:, None] * obs
        w = (posterior / posterior.sum(0)).mean(1)
    return w / w.sum()


def bootstrap(d):
    # Resample complete images, never individual cells.
    v = d.reshape(-1, 12).mean(1)
    rng = np.random.default_rng(710)
    means = v[rng.integers(len(v), size=(2000, len(v)))].mean(1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def evaluate(tune_data, test_data, prior, group, tables):
    y, p = distributions(tune_data, prior, group, tables)
    configs = {
        "original_only": [0],
        "gain_only": [0, 1],
        "small": [0, 1, 4],
        "keys_only": [0, 1, 2, 3],
        "groups_only": [0, 4, 5, 6],
        "full": list(range(7)),
    }
    params = {k: tune(y, p[2:], idx) for k, idx in configs.items()}
    del p
    y, p = distributions(test_data, prior, group, tables)
    hit, loss, metrics = {}, {}, {}

    def measure(name, probs):
        loss[name] = -np.log2(probs[np.arange(len(y)), y])
        hit[name] = (probs.argmax(1) == y).astype(float)
        metrics[name] = {
            "bits": float(loss[name].mean()),
            "accuracy": float(hit[name].mean()),
        }

    measure("local", p[0])
    measure("hand", p[1])
    measure("original", p[2])
    for name, w in params.items():
        measure(name, (w @ p[2:].reshape(len(w), -1)).reshape(-1, 256))
    sources = test_data[2]
    assert len(np.unique(sources)) == len(sources)
    assert (
        len(y) == 11520 and abs(metrics["original"]["accuracy"] - 0.08940972) < 0.0001
    )
    assert abs(metrics["original"]["bits"] - 6.910169) < 0.001
    cmp = {}
    for name in ("original", "small", "keys_only"):
        improvement = hit["full"] - hit[name]
        diff = loss["full"] - loss[name]
        cmp[name] = {
            "hit_ci": bootstrap(improvement),
            "bits_ci": bootstrap(diff),
            "won": int((improvement > 0).sum()),
            "lost": int((improvement < 0).sum()),
            "bits_difference": float(diff.mean()),
        }
    # Keep a source-level audit trail including exact masked cell indices.
    np.savez_compressed(
        RUN / "group_trials.npz",
        sources=sources,
        queries=test_data[1],
        truth=y,
        **{"bits_" + k: v.astype("f") for k, v in loss.items()},
        **{"hits_" + k: v.astype(bool) for k, v in hit.items()},
    )
    chosen = (
        "full"
        if metrics["full"]["bits"] < metrics["original"]["bits"]
        and metrics["full"]["accuracy"] > metrics["original"]["accuracy"]
        else "original_only"
    )
    return {
        "comparisons": cmp,
        "scores": metrics,
        "weights": {k: v.tolist() for k, v in params.items()},
        "heads": NAMES,
        "default": chosen,
    }, params[chosen]


def transfers(data, book, group, centers, support):
    # Show a single recurrent pattern in each of many different held-out contexts.
    x, _, ids = data
    keylist = np.arange(65536)[:, None] // PLACE % 16
    diverse = np.array([len(set(row)) >= 3 for row in keylist])
    key = int(np.where(diverse, support[0], -1).argmax())
    shape = centers[keylist[key]]
    summary = []
    for r in RADII:
        # Stamp the *same* program into each host with native colors and fixed contrast.
        cells = members(16 * 32 + 16, r)
        after = np.stack([replace_group(z, 16, 16, r, shape, 8) for z in x])
        region = np.zeros(1024, bool)
        region[cells] = True
        region = region.reshape(32, 32).repeat(4, 0).repeat(4, 1)
        spill = 0
        similarity = []
        before_values = []
        for i in range(0, len(x), 24):
            old = render(x[i : i + 24], book)
            new = render(after[i : i + 24], book)
            spill += int((old[:, ~region] != new[:, ~region]).any(-1).sum())
            for j, k in enumerate(cells):
                y, c = divmod(int(k), 32)
                patch = (
                    new[:, y * 4 : y * 4 + 4, c * 4 : c * 4 + 4]
                    .mean(-1)
                    .reshape(len(old), 16)
                )
                ac = patch - patch.mean(1, keepdims=True)
                similarity.extend(
                    (ac @ book[shape[j]])
                    / (4 * np.maximum(np.linalg.norm(ac, axis=1), 1e-8))
                )
            before_values.extend(np.abs(old[:, region] - new[:, region]).mean((1, 2)))
        similarity = (
            np.array(similarity)
            .reshape(-1, 4, 24)
            .transpose(0, 2, 1)
            .reshape(-1, 4)
            .mean(1)
        )
        examples = []
        for i in [np.argmin(similarity), np.argmax(similarity)]:
            examples.append(
                {
                    "source": int(ids[i]),
                    "mean_cosine": float(similarity[i]),
                    "colors": x[i].reshape(-1, 5)[cells, :3].tolist(),
                }
            )
        # Exact *family* tuple recurrence with active cells in natural hosts.
        idx = members(np.flatnonzero((np.arange(1024) & (33 * r)) == 0), r)
        z = x.reshape(len(x), 1024, 5)
        active = (z[..., 4][:, idx] > 0).all(2)
        raw = (group[z[..., 3]][:, idx] @ PLACE)[active]
        summary.append(
            {
                "radius": r,
                "active": len(raw),
                "reused_fraction": float((support[RADII.index(r), raw] >= 5).mean()),
                "natural_matches": int((raw == key).sum()),
                "spill": spill,
                "mean_change": float(np.mean(before_values)),
                "mean_cosine": float(similarity.mean()),
                "examples": examples,
            }
        )
    return {
        "key": key,
        "patterns": shape.tolist(),
        "fit_sources": int(support[0, key]),
        "scales": summary,
    }


def main():
    if (RUN / "grammar.npz").exists():
        prior = np.load(RUN / "grammar.npz")["prior"]
    else:
        counts = np.load(CACHE / "prior.npz")["counts"].astype(np.int64)
        prior = (counts + 1) / (counts.sum(1, keepdims=True) + 256)
    book = np.load(RUN / "book.npy")
    group, centers = families(book)
    tables, support, size, split = collect(group)
    print("train", size, "counts", tables.sum(1), flush=True)
    stats, w = evaluate(split["tune"], split["test"], prior, group, tables)
    stats.update(
        fit_images=size,
        tune_images=len(split["tune"][0]),
        test_images=len(split["test"][0]),
        book_sha256=hashlib.sha256((RUN / "book.npy").read_bytes()).hexdigest(),
        transfers=transfers(split["test"], book, group, centers, support),
    )
    np.savez_compressed(
        RUN / "groups.npz",
        group=group,
        tables=tables,
        centers=centers,
        weights=w,
        support=support,
    )
    (RUN / "groups.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["scores"], stats["weights"]["full"], flush=True)


if __name__ == "__main__":
    main()
