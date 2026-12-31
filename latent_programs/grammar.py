"""Fit composition tables, an auditable attention head and language associations."""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, hstack

from codec import GAIN, color_code, heldout, rgb
from fit import kmeans
from program import NCTX, attend, combine, features, tokens

CACHE, OUT = Path("cache"), Path("run")


def batches(path):
    with np.load(path) as f:
        x, ids = f["x"], f["id"]
    for i in range(0, len(ids), 256):
        yield x[i : i + 256], ids[i : i + 256]


def dc(x):
    n, h, w, _ = x.shape
    raw = torch.as_tensor(x, device="cuda", dtype=torch.float32)
    return raw.reshape(n, h // 4, 4, w // 4, 4, 3).mean((2, 4)).cpu().numpy()


def assignment(x, book):
    n, h, w, _ = x.shape
    ac = torch.as_tensor(x, device="cuda", dtype=torch.float32).mean(-1)
    ac = ac.view(n, h // 4, 4, w // 4, 4).transpose(2, 3).reshape(n, h // 4, w // 4, 16)
    scores = (ac - ac.mean(-1, keepdim=True)) @ book.T / 16
    v, j = scores.max(-1)
    g = torch.bucketize(
        v, torch.tensor((GAIN[:-1] + GAIN[1:]) / 2, device="cuda"), right=True
    )
    return (g * 256 + j).cpu().numpy()


def learn_visual(files):
    rng = np.random.default_rng(52)
    torch.manual_seed(52)
    thumbs, all_ids, split = [], [], []
    for path in files:
        for x, ids in batches(path):
            thumbs.append(dc(dc(x)))
            all_ids.extend(ids)
            split.extend(heldout(ids))
    thumb = np.concatenate(thumbs)
    test = np.array(split)
    flat = torch.tensor(thumb.reshape(len(thumb), -1), device="cuda")
    centers = kmeans(flat[~test], 512, 24)
    centers_gpu = torch.tensor(centers, device="cuda")
    label = (
        torch.cat([torch.cdist(a, centers_gpu).argmin(1) for a in flat.split(1024)])
        .cpu()
        .numpy()
    )
    np.savez(CACHE / "labels.npz", label=label, ids=all_ids, test=test)
    print("layout training images", (~test).sum(), flush=True)
    book = torch.tensor(np.load(OUT / "book.npy"), device="cuda")
    hist = np.zeros((2, NCTX, 16, 256), np.int64)
    audit = {"tune": [], "test": []}
    for path in files:
        for x, ids in batches(path):
            mask = heldout(ids)
            mean = dc(x)
            for scale, a in enumerate((mean, x)):
                color = rgb(color_code(dc(mean) if not scale else mean))
                pair = assignment(a, book)
                ctx, keys = features(color)
                counts = np.bincount(
                    (ctx[~mask] * 4096 + pair[~mask]).ravel(), minlength=NCTX * 4096
                )
                hist[scale] += counts.reshape(NCTX, 16, 256)
                if scale and path.name.startswith("coco"):
                    for stage, subset in [("tune", ~mask), ("test", mask)]:
                        # Uniform selection of cells with visible contrast. One query at a time.
                        for i in rng.choice(
                            np.flatnonzero(subset), min(2, subset.sum()), replace=False
                        ):
                            v = pair[i].ravel()
                            valid = np.flatnonzero(v >= 256)
                            if len(valid) >= 12:
                                q = rng.choice(valid, 12, replace=False)
                                audit[stage].append(
                                    (
                                        keys[i].reshape(-1, 6),
                                        v % 256,
                                        v // 256,
                                        q,
                                        ctx[i].ravel()[q],
                                    )
                                )
        print(path, flush=True)
    fine = hist[1, :, 1:].sum(1)
    prior = (fine + 1) / (fine.sum(1, keepdims=True) + 256)
    attention, metrics = fit_head(audit, prior)
    metrics.update(
        train_images=int((~test).sum()),
        heldout_images=int(test.sum()),
        active_shapes=int(np.count_nonzero(fine.sum(0))),
        contexts=int((fine.sum(1) > 0).sum()),
    )
    np.savez_compressed(
        CACHE / "visual.npz",
        layouts=centers.reshape(-1, 8, 8, 3),
        layout_count=np.bincount(label[~test], minlength=512),
        coarse=hist[0],
        fine=hist[1],
        prior=prior,
        **attention,
    )
    save("visual", metrics)


def fit_head(audit, prior):
    def evaluate(data, temp, alphas):
        truth, pred, base = [], [], []
        for i in range(0, len(data), 32):
            keys, ids, gain, q, ctx = map(np.stack, zip(*data[i : i + 32]))
            votes, _ = attend(keys, ids, gain, q, temp)
            truth.append(np.take_along_axis(ids, q, 1).ravel())
            base.append(prior[ctx].reshape(-1, 256))
            pred.append(votes.reshape(-1, 256))
        y = np.concatenate(truth)
        b, v = np.vstack(base), np.vstack(pred)
        for alpha in alphas:
            p = combine(b, v, alpha)
            yield {
                "temp": temp,
                "alpha": alpha,
                "queries": len(y),
                "bits": float(-np.log2(p[np.arange(len(y)), y]).mean()),
                "accuracy": float((p.argmax(1) == y).mean()),
            }

    grid = [
        r
        for t in (0.04, 0.16, 0.64, 2.56)
        for r in evaluate(audit["tune"], t, [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6])
    ]
    best = min(grid, key=lambda r: r["bits"])
    baseline, chosen = evaluate(audit["test"], best["temp"], [0, best["alpha"]])
    return {"temp": best["temp"], "alpha": best["alpha"]}, {
        "tune": grid,
        "local": baseline,
        "attention": chosen,
    }


def save(name, obj):
    (OUT / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    print(name, {k: v for k, v in obj.items() if k != "tune"}, flush=True)


def edits():
    # Fit a transparent additive word -> RGB displacement table. No target at inference.
    text, shift, ids, source = [], [], [], []
    magnitude = np.zeros(4)
    for path in sorted(CACHE.glob("edit[0-9][0-9].npz")):
        with np.load(path) as f:
            w = f["mask"].astype(np.float32) / 255
            x = f["x"].astype(np.float32)
            d = f["y"].astype(np.float32) - x
            e = np.abs(d).mean(-1)
            magnitude += [(e * w).sum(), w.sum(), (e * (1 - w)).sum(), (1 - w).sum()]
            src = (w[..., None] * x).sum((1, 2)) / np.maximum(w.sum((1, 2))[:, None], 1)
            diff = (w[..., None] * d).sum((1, 2)) / np.maximum(
                w.sum((1, 2))[:, None], 1
            )
            for color, s, t, i, area in zip(
                src, diff, f["text"], f["id"], w.sum((1, 2))
            ):
                if area > 1:
                    text.append(tokens(t))
                    shift.append(s)
                    source.append(color)
                    ids.append(i)
    y = np.array(shift)
    test = heldout(ids)
    counts = Counter(w for line, h in zip(text, test) if not h for w in line)
    names = sorted(w for w, n in counts.items() if n >= 6)
    lookup = {w: i for i, w in enumerate(names)}
    r, c = zip(
        *[(i, lookup[w]) for i, line in enumerate(text) for w in line if w in lookup]
    )
    a = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(y), len(names)))
    color = np.c_[np.ones(len(y)), (np.array(source) - 128) / 64]

    def ridge(design):
        train = design[~test]
        return np.linalg.solve(
            (train.T @ train).toarray() + 10 * np.eye(design.shape[1]),
            train.T @ y[~test],
        )

    color_only = ridge(csr_matrix(color))
    joined = hstack([csr_matrix(color), a], format="csr")
    fitted = ridge(joined)
    train = a[~test]
    bias = y[~test].mean(0)
    delta = np.linalg.solve(
        (train.T @ train).toarray() + 10 * np.eye(len(names)),
        train.T @ (y[~test] - bias),
    )
    prediction = a[test] @ delta + bias

    def mae(v):
        return float(np.abs(y[test] - v).mean())

    save(
        "edits",
        {
            "train": int((~test).sum()),
            "test": int(test.sum()),
            "sources": len(set(ids)),
            "inside_pixel_change": float(magnitude[0] / magnitude[1]),
            "outside_pixel_change": float(magnitude[2] / magnitude[3]),
            "color_mae": mae(color[test] @ color_only),
            "joint_mae": mae(joined[test] @ fitted),
            "zero_mae": mae(0),
            "bias_mae": mae(bias),
            "words_mae": mae(prediction),
            "terms": len(names),
        },
    )
    np.savez(
        CACHE / "edits.npz",
        edit_words=names,
        delta=fitted[4:],
        bias=fitted[0],
        source_map=fitted[1:4],
    )


def language():
    with np.load(CACHE / "labels.npz") as f:
        idx, layout, test = f["ids"], f["label"], f["test"]
    n = len(idx) - 9647
    mapping = {int(k): i for i, k in enumerate(idx[:n])}
    assert len(mapping) == n == 117266
    lines = [set() for _ in range(len(idx))]
    locations = {}
    # Retain word-specific mean pointer position per image for an independent grounding test.
    for path in sorted(CACHE.glob("ln*.jsonl")):
        for line in path.open():
            key, spans = json.loads(line)
            if key not in mapping:
                continue
            i = mapping[key]
            for s, x, y in spans:
                for w in tokens(s):
                    lines[i].add(w)
                    if not test[i]:
                        a = locations.setdefault(w, [0.0, 0.0, 0])
                        a[0] += x
                        a[1] += y
                        a[2] += 1
    with np.load(CACHE / "docci_images.tar.npz") as f:
        assert np.array_equal(idx[n:], f["id"])
        for j, t in enumerate(f["text"]):
            lines[n + j].update(tokens(t))
    counts = Counter(w for i, row in enumerate(lines) if not test[i] for w in row)
    words = sorted(w for w, c in counts.items() if c >= 30)
    look = {w: i for i, w in enumerate(words)}
    wc = np.zeros((len(words), 512), np.int32)
    for i, row in enumerate(lines):
        if not test[i]:
            for w in row:
                if w in look:
                    wc[look[w], layout[i]] += 1
    prior = (np.bincount(layout[~test], minlength=512) + 1) / (sum(~test) + 512)
    ratio = np.log((wc + 15 * prior) / (wc.sum(1, keepdims=True) + 15) / prior)
    result = {}
    for name, area in [("narratives", range(n)), ("docci", range(n, len(idx)))]:
        pairs = []
        for i in area:
            terms = [look[w] for w in sorted(lines[i]) if w in look]
            if test[i] and terms:
                score = np.log(prior) + ratio[terms].sum(0)
                pairs.append((layout[i], score.argmax(), prior.argmax()))
        y, h, b = np.array(pairs).T
        result[name] = {
            "train": sum(bool(lines[i]) and not bool(test[i]) for i in area),
            "test": len(y),
            "layout_top1": float((y == h).mean()),
            "prior_top1": float((y == b).mean()),
        }
    loc = np.array([locations.get(w, [0, 0, 0]) for w in words])
    loc[:, :2] /= np.maximum(1, loc[:, 2:])
    result["word_types"] = len(words)
    save("language", result)
    np.savez_compressed(CACHE / "words.npz", word_count=wc, words=words, points=loc)


def export():
    data = {}
    for kind in ("visual", "words", "edits"):
        with np.load(CACHE / (kind + ".npz")) as f:
            data.update(dict(f))
    np.savez_compressed(OUT / "grammar.npz", **data)


if __name__ == "__main__":
    start = time.time()
    files = sorted(CACHE.glob("coco*.npz")) + [CACHE / "docci_images.tar.npz"]
    assert len(files) == 41 and all(x.exists() for x in files)
    assert (
        len(list(CACHE.glob("edit[0-9][0-9].npz"))) == 51
        and len(list(CACHE.glob("ln*.jsonl"))) == 4
    )
    learn_visual(files)
    edits()
    language()
    export()
    print("elapsed", time.time() - start)
