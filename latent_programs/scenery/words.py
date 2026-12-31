"""Post-hoc caption probe. No captions participate in visual clustering.

The statistic is the number of held-out photos whose own cluster predicts
at least one caption word. Its null randomly reassigns the observed cluster
IDs to those same photos, preserving cluster sizes and caption co-occurrence.
A positive result measures association with words, not semantic purity.
"""

import math
import re
from collections import Counter

import numpy as np

_STOP_TEXT = """
a an the this that these those some any all each both either other and or but as
if than so for of to with by from at on in into over under about along through
around between near behind up down out off next i me my we our you your he him his
she her they them their it its who what which where when there here then while is
are was were be being been do does did can will has have had having not very also
just s t
"""
_STOP = frozenset(_STOP_TEXT.split())
_TOKEN = re.compile("[a-z]+")
_TOP = 5
_DRAWS = 999
_SEED = 314159


def _document(lines):
    # Repetitions within and across captions of one image count once.
    return set(_TOKEN.findall(" ".join(lines).lower())) - _STOP


def _rank(local, size, df, n, minimum):
    """Rank overrepresented words by standardized hypergeometric residual."""
    if not 0 < size < n:
        return []
    ranked = []
    for word, hits in local.items():
        if not minimum <= df[word] < n or hits * n <= size * df[word]:
            continue
        p = df[word] / n
        variance = size * p * (1 - p) * (n - size) / (n - 1)
        z = (hits - size * p) / math.sqrt(variance)
        ranked.append((-z, word))
    return [word for _, word in sorted(ranked)[:_TOP]]


def _metrics(hits, count, global_hits, total):
    expected = count * global_hits / total if total else 0.0
    return {
        "hits": hits,
        "rate": hits / count if count else None,
        "expected_hits": expected,
        "enrichment": hits / expected if expected else None,
    }


def probe(train_ids, test_ids, captions):
    """Evaluate fixed {image_id: cluster_id} maps using human captions.

    Each image must have captions. The test split never affects word selection.
    Per-cluster scores are descriptive. The one-sided permutation test is
    computed only for the aggregate, counting each test image once.
    """
    if train_ids.keys() & test_ids.keys():
        raise ValueError("train and test must have disjoint image IDs")
    if not train_ids or not test_ids:
        raise ValueError("both splits must contain photos")
    if any(not captions.get(i) for i in train_ids.keys() | test_ids.keys()):
        raise ValueError("each photo needs captions")

    labels = sorted(set(train_ids.values()) | set(test_ids.values()))
    train_n, test_n = len(train_ids), len(test_ids)
    sizes = Counter(train_ids.values())
    local = {k: Counter() for k in labels}
    df = Counter()
    for i, k in train_ids.items():
        words = _document(captions[i])
        local[k].update(words)
        df.update(words)
    minimum = max(2, math.ceil(train_n * 0.005))
    selected = {k: _rank(local[k], sizes[k], df, train_n, minimum) for k in labels}

    ids = sorted(test_ids)
    docs = [_document(captions[i]) for i in ids]
    index = {k: j for j, k in enumerate(labels)}
    assigned = np.array([index[test_ids[i]] for i in ids])
    # One column per cluster gives whether each photo would count under it.
    matches = np.zeros((test_n, len(labels)), dtype=bool)
    clusters = {}
    for j, k in enumerate(labels):
        members = assigned == j
        count = int(members.sum())
        stats = {}
        for word in selected[k]:
            present = np.array([word in doc for doc in docs])
            matches[:, j] |= present
            global_hits = int(present.sum())
            stats[word] = {
                "train_hits": local[k][word],
                "train_df": df[word],
                "test_df": global_hits,
                **_metrics(int(present[members].sum()), count, global_hits, test_n),
            }
        hits = int(matches[members, j].sum())
        clusters[str(k)] = {
            "train_n": sizes[k],
            "test_n": count,
            "words": selected[k],
            "stats": stats,
            **_metrics(hits, count, int(matches[:, j].sum()), test_n),
        }

    total = sum(c["hits"] for c in clusters.values())
    expected = sum(c["expected_hits"] for c in clusters.values())
    rng = np.random.default_rng(_SEED)
    rows = np.arange(test_n)
    null = np.array(
        [matches[rows, rng.permutation(assigned)].sum() for _ in range(_DRAWS)]
    )
    return {
        "train_n": train_n,
        "test_n": test_n,
        "min_train_df": minimum,
        "top_k": _TOP,
        "clusters": clusters,
        "hits": total,
        "rate": total / test_n,
        "expected_hits": expected,
        "enrichment": total / expected if expected else None,
        "permutation": {
            "draws": _DRAWS,
            "seed": _SEED,
            "mean_hits": float(null.mean()),
            "p95_hits": int(np.quantile(null, 0.95, method="higher")),
            "p_value": (1 + int((null >= total).sum())) / (_DRAWS + 1),
        },
    }
