"""Fit one compact map into the shared vocabulary. See PROTOCOL.md."""

import json
from math import comb

import cv2
import numpy as np

from .legacy import aggregate, normalize
from .source import CACHE, OUT, ROOT


def read(path):
    return json.loads((ROOT / path).read_bytes())


def splits(ids):
    pool = read("semantic_fit/pool.json")
    excluded = {
        i
        for group in (pool["labels"], read("semantic_fit/roster.json"))
        for row in group.values()
        for i in row
    }
    excluded.update(r["image_id"] for r in read("run/vocab_struct/subjects.json").values() if "image_id" in r)
    picks = read("vocab_photos/picks.json")
    excluded.update(r["uid"] for r in picks.values())
    audit = {uid: n for n, row in pool["audit"].items() for uid in row}
    assert set(audit).isdisjoint(excluded)
    test = (ids % 5 == 3) & ~np.isin(ids, [*excluded, *audit])
    train = ~test & ~np.isin(ids, list(audit))
    assert train.sum() + test.sum() + len(audit) == len(ids)
    return train, test, audit


def dictionary(raw):
    rng = np.random.default_rng(71)
    x = raw.reshape(-1, 128)
    x = x[rng.choice(len(x), size=20000, replace=False)]
    mu = x.mean(0)
    x -= mu
    _, v = np.linalg.eigh(x.T @ x)
    proj = v[:, -32:].copy()
    x = x @ proj
    cv2.setRNGSeed(77)
    _, _, centers = cv2.kmeans(x, 80, None, (cv2.TERM_CRITERIA_MAX_ITER, 16, 0), 1, cv2.KMEANS_PP_CENTERS)
    return {"mu": mu, "proj": proj, "centers": centers}


def train_model():
    cv2.setNumThreads(1)
    with np.load(CACHE / "features.npz") as d:
        ids, x, raw = d["ids"], d["global_"], d["local"]
    train, test, audit = splits(ids)
    labels = read(CACHE / "labels.json")
    targets = [{n for n, a in labels[str(uid)].items() if a >= 0.025} for uid in ids]
    keys = set(read("../docs/vocabulary.json")["concepts"]) - {"person"}
    names = sorted(n for n in keys if sum(n in t for i, t in enumerate(targets) if train[i]) >= 8)
    y = np.asarray([[n in t for n in names] for t in targets], np.float32)
    print(len(names), names, train.sum(), test.sum(), flush=True)
    targets = (y - y[train].mean(0)) / np.sqrt(y[train].mean(0))
    w = dictionary(raw[train])
    v = np.stack([aggregate(row, w) for row in raw])
    allx = np.column_stack((x, v))
    w.update(mean=allx[train].mean(0), std=allx[train].std(0) + 1e-5, names=np.array(names))
    z = normalize(allx, w)
    coef = np.zeros((z.shape[1], y.shape[1]), np.float32)
    first = x.shape[1]
    scores = {}
    for tag, section in (("moments", slice(None, first)), ("sift", slice(first, None))):
        a = z[train, section]
        fit = a.T @ np.linalg.solve(
            a @ a.T + np.eye(len(a), dtype=np.float32) * a.shape[1] * 0.5, targets[train]
        )
        scores[tag] = z[:, section] @ fit
        coef[section] = 0.5 * fit
    w["coef"] = coef
    scores["model"] = z @ coef
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / "model.npz", **w)
    scores["frequency"] = np.broadcast_to(y[train].sum(0), y.shape)
    ok = test & y.any(axis=1)
    metrics = {}
    for tag, val in scores.items():
        ix = np.argsort(-val, axis=1, kind="stable")
        hits = np.take_along_axis(y, ix, axis=1)
        metrics[tag] = {str(k): int(hits[ok, :k].any(1).sum()) for k in (1, 5)}
    c = len(names)
    metrics["uniform_expected_hits"] = {
        str(k): round(sum(1 - comb(c - int(m), k) / comb(c, k) for m in y[ok].sum(1)), 2) for k in (1, 5)
    }
    print("evaluation", ok.sum(), metrics, flush=True)
    six = sorted(set(audit.values()))
    az = []
    old = {r["uid"]: r["v2"]["subject"] for r in read("run/semantic_fit/v2/audit.json")["cases"]}
    predictions = []
    for uid, row, truth, held in zip(ids, scores["model"], y, test, strict=True):
        if uid in audit:
            names_ranked = [names[i] for i in np.argsort(-row, kind="stable")]
            az.append(
                {
                    "uid": int(uid),
                    "name": audit[uid],
                    "rank": names_ranked.index(audit[uid]) + 1,
                    "old": old[uid],
                    "restricted": next(n for n in names_ranked if n in six),
                    "top": names_ranked[:5],
                }
            )
        elif held:
            ix = np.argsort(-row, kind="stable")[:5]
            predictions.append(
                {
                    "uid": int(uid),
                    "tags": [names[j] for j in truth.nonzero()[0]],
                    "top": [names[j] for j in ix],
                    "scores": [round(float(n), 5) for n in row[ix]],
                }
            )
    print("audit", [(r["name"], r["rank"], r["restricted"]) for r in az], flush=True)
    results = {
        "names": names,
        "train_count": len(ids[train]),
        "counts": dict(zip(names, y[train].sum(0).astype(int).tolist())),
        "test_count": int(test.sum()),
        "eligible": int(ok.sum()),
        "hits": metrics,
        "audit": az,
        "test": predictions,
        "training_ids": ids[train].tolist(),
    }
    results["audit_hits"] = {
        "v2_top1": sum(r["old"] == r["name"] for r in az),
        "restricted_top1": sum(r["restricted"] == r["name"] for r in az),
        "all_top1": sum(r["rank"] == 1 for r in az),
        "all_top5": sum(r["rank"] <= 5 for r in az),
    }
    print("audit hits", results["audit_hits"])
    (OUT / "evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    train_model()
