"""Precommitted cross-fitted tests. No retraining in this module."""

import json

import numpy as np

from knowledge.fetch import digest
from knowledge.study import nouns

from .data import CACHE
from .fit import VARIANTS
from .model import DIM, OUT, Learner, fold, keys, signed_field
from .prepare import load, supports


def means(x, idx):
    if x.ndim == 1:
        return np.bincount(idx, weights=x) / np.bincount(idx)
    return np.stack([means(a, idx) for a in x.T], 1)


def intervals(deltas, unit, word):
    """Paired differences, fixed equal-type weights, resampled by unit or type."""
    types, wid = np.unique(word, return_inverse=True)
    weights = 1 / np.bincount(wid)[wid]
    ids = np.unique(unit, return_inverse=True)[1]
    m = np.bincount(ids, weights=weights)
    sums = np.stack([np.bincount(ids, weights=v * weights) for v in deltas.values()], 1)
    rng = np.random.default_rng(2059)
    by_source = []
    for _ in range(25):
        idx = rng.integers(len(m), size=(80, len(m)))
        counts = np.stack([np.bincount(x, minlength=len(m)) for x in idx]).astype(
            np.float64
        )
        by_source.append((counts @ sums) / (counts @ m)[:, None])
    per_word = means(np.stack(list(deltas.values()), 1), wid)
    by_word = []
    for _ in range(20):
        take = rng.integers(len(types), size=(100, len(types)))
        by_word.append(per_word[take].mean(1))

    def bounds(samples):
        return np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0).T

    return {
        key: {"mean": float(estimate), "source": a.tolist(), "word": b.tolist()}
        for key, estimate, a, b in zip(
            deltas, per_word.mean(0), bounds(by_source), bounds(by_word), strict=True
        )
    }


def filters(learner, memory, variants):
    roles = np.array([fold(w) for w in memory.names])
    out = {v: np.zeros((len(roles), DIM), np.float32) for v in variants}
    for r in range(5):
        rows = np.where(roles == r)[0]
        k = keys(memory.sums[rows], memory.n[rows], learner.maps[r])
        for variant in variants:
            weights = learner.program["folds"][r][variant]
            for i, t in zip(rows, k):
                out[variant][i] = signed_field(t, weights)
    return out


def permute(memory):
    """Derange within each held fifth and local support band."""
    rng = np.random.default_rng(998)
    indices = np.arange(len(memory.n))
    roles = np.array([fold(w) for w in memory.names])
    for r in range(5):
        use = np.flatnonzero(roles == r)
        order = use[np.argsort(memory.n[use], kind="stable")]
        for group in np.array_split(order, max(1, len(order) // 24)):
            shuffled = rng.permutation(group)
            indices[shuffled] = np.roll(shuffled, 1)
    return indices


def predictors(learner):
    stages, later = supports()
    if not np.array_equal(stages[None].names, learner.total.names):
        raise ValueError("wrong vocabulary")
    for memory, check in [(stages[None], learner.initial), (later, learner.later)]:
        if not np.array_equal(memory.n, check.n) or not np.array_equal(
            memory.sums, check.sums
        ):
            raise ValueError("wrong support records")
    fields = filters(learner, learner.total, VARIANTS)
    fields["shuffled"] = fields["full"][permute(learner.total)]
    fields["unseen"] = np.zeros_like(fields["full"])
    for k, memory in stages.items():
        fields["initial" if k is None else f"after_{k}"] = filters(
            learner, memory, ["full"]
        )["full"]
    # Previously acquired words stay frozen as new bindings are added.
    return fields


def score(x, index, fields):
    # Never look up an unknown term using Python's negative indexing convention.
    use = index >= 0
    result = {}
    for name, bank in fields.items():
        s = np.zeros(len(index), np.float64)
        for start in range(0, len(index), 2048):
            rows = np.flatnonzero(use[start : start + 2048]) + start
            s[rows] = np.einsum("nd,nd->n", x[rows], bank[index[rows]]) / 127
        result[name] = s
    return result


def describe(scores, words, source, mask, uncertainty=True):
    if not mask.any():
        return {"terms": 0}
    words = words[mask]
    source = source[mask]
    types, idx = np.unique(words, return_inverse=True)
    values = {k: v[mask] for k, v in scores.items()}
    losses = {k: np.logaddexp(0, -2 * v) / np.log(2) for k, v in values.items()}
    results = {
        "terms": len(types),
        "pairs": len(words),
        "sources": len(set(source)),
        "bits": {k: float(means(v, idx).mean()) for k, v in losses.items()},
        "accuracy": {
            k: float(means(0.5 + 0.5 * np.sign(v), idx).mean())
            for k, v in values.items()
        },
    }
    if uncertainty:
        delta = {k: v - losses["full"] for k, v in losses.items() if k != "full"}
        for k in ("after_1", "after_4", "after_8"):
            delta["acquisition_" + k] = losses["unseen"] - losses[k]
        results["bits_saved"] = intervals(delta, source, words)
    return results


def domain(split, learner, fields, ledger, train_ids, lexicon):
    src, words, x = load(split)
    if not train_ids.isdisjoint(src):
        raise ValueError("training or calibration source reused")
    idx = np.array([learner.lookup.get(w, -1) for w in words])
    known = np.array([w in lexicon for w in words])
    reserved = np.array([fold(w) == 0 for w in words])
    n = np.where(idx >= 0, learner.initial.n[idx], 0)
    common = n >= 8
    output = {}
    scores = score(x, idx, fields)
    for name, mask in {
        "primary": known & common,
        "pilot_reserved": known & common & reserved,
        "all_words": common,
        "sparse": known & (n > 0) & (n < 8),
        "unseen_initial": known & (n == 0),
    }.items():
        output[name] = describe(
            scores, words, src, mask, name in ("primary", "pilot_reserved", "all_words")
        )
    types, inverse, counts = np.unique(words, return_inverse=True, return_counts=True)
    losses = {
        k: means(np.logaddexp(0, -2 * v) / np.log(2), inverse)
        for k, v in scores.items()
    }
    correct = means(0.5 + 0.5 * np.sign(scores["full"]), inverse)
    for j, word in enumerate(types):
        i = learner.lookup.get(word)
        row = {
            "domain": split,
            "word": word,
            "fold": fold(word),
            "noun": word in lexicon,
            "initial": int(learner.initial.n[i]) if i is not None else 0,
            "revised": int(learner.total.n[i]) if i is not None else 0,
            "queries": int(counts[j]),
            "accuracy": round(float(correct[j]), 6),
            "bits": {k: round(float(v[j]), 6) for k, v in losses.items()},
        }
        print(json.dumps(row, separators=(",", ":")), file=ledger)
    return output


def verify():
    inputs = {}
    training = set()
    for dataset in ("train", "validation", "external", "video"):
        path = CACHE / f"{dataset}.json"
        m = json.loads(path.read_text())
        for split, d in m["folds"].items():
            if digest(CACHE / (split + ".npz")) != d["sha256"]:
                raise ValueError("question index changed")
            if dataset == "train":
                with np.load(CACHE / (split + ".npz")) as data:
                    ids = set(data["source"])
                    if not training.isdisjoint(ids):
                        raise ValueError("repeated support source")
                    training.update(ids)
        inputs[dataset] = m
    if json.loads((OUT / "statistics.json").read_text())["training_sha256"] != digest(
        CACHE / "train.json"
    ):
        raise ValueError("wrong training index")
    if json.loads((OUT / "rules.json").read_text())["statistics_sha256"] != digest(
        OUT / "statistics.json"
    ):
        raise ValueError("wrong weights")
    return inputs, training


def main():
    inputs, training = verify()
    learner = Learner()
    fields = predictors(learner)
    lexicon = nouns()
    report = {}
    with (OUT / "terms.jsonl").open("w") as ledger:
        for split in ("validation", "external", "video"):
            report[split] = domain(split, learner, fields, ledger, training, lexicon)
            d = report[split]["primary"]
            print(
                split,
                d["terms"],
                d["pairs"],
                d["bits"],
                d["accuracy"]["full"],
                flush=True,
            )
    for name, data in [("study", report), ("manifest", inputs)]:
        (OUT / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
