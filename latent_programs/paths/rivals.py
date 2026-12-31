"""Where do the coefficients land when they miss the named subject?"""

import json
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from consensus.data import CACHE as EARLIER
from consensus.fusion import Q
from contours.generate import draw
from discovery.hidden import interval
from discovery.review import tasks
from distinctive.attribution import trace_ids
from knowledge.grounding import masks
from provenance.trace import digest

from .data import CACHE, ROOT
from .score import write
from .shape import MODELS

TARGET = "@target"
UNKNOWN = "@unknown"
OTHER = "@unassigned"


def lookup(maps, word):
    if word not in maps:
        return [UNKNOWN], np.ones((1, 1025))
    rest = sorted(set(maps) - {word})
    x = np.array([np.r_[maps[k].ravel(), False] for k in [word, *rest]])
    x[1:, x[0]] = False
    y = np.vstack([x, ~x.any(0)])
    return [TARGET, *rest, OTHER], y / y.sum(0)


def classify(traces, labels, *, evaluation=None, folders=None):
    @lru_cache(maxsize=64)
    def units(uid, w):
        return lookup(labels[uid], w)

    if evaluation is None:
        evaluation = json.loads((ROOT / "evaluation.json").read_bytes())
    if folders is None:
        folders = [("previous", EARLIER), ("paths", CACHE)]
    results = {}
    for key, folder in folders:
        entries = results[key] = {}
        for w in evaluation:
            poses = entries[w] = []
            for t, e in zip(traces[w][key], evaluation[w][key], strict=True):
                with np.load(folder / "maps" / t["file"]) as f:
                    sites, coeff = f["sites"], f["coeff"]
                assert digest(sites, coeff) == t["hash"]
                values = defaultdict(lambda: np.zeros(3))
                for j, uid in enumerate(t["source_ids"]):
                    names, codes = units(uid, w)
                    counts = np.stack(
                        [
                            np.bincount(sites[j], weights=v, minlength=1025)
                            for v in coeff[:, j]
                        ]
                    ) / (Q * sites.shape[1])
                    for name, output in zip(names, codes @ counts.T, strict=True):
                        values[name] += output
                components = {
                    k: v.tolist()
                    for k, v in sorted(values.items())
                    if v.any() or k.startswith("@")
                }
                for k in [TARGET, OTHER, UNKNOWN]:
                    components.setdefault(k, [0.0, 0.0, 0.0])
                fractions = np.stack(
                    [
                        components[TARGET],
                        sum(
                            (
                                np.array(v)
                                for k, v in components.items()
                                if not k.startswith("@")
                            ),
                            start=np.zeros(3),
                        ),
                        components[OTHER],
                        components[UNKNOWN],
                    ],
                    axis=-1,
                )
                np.testing.assert_allclose(fractions, e["bands"], atol=1e-9)
                poses.append(components)
    return results


def leader(row, band=0):
    return max(
        [(v[band], k) for k, v in row.items() if not k.startswith("@")],
        default=(0.0, None),
    )


def summary(records):
    draws = {}
    bank = MODELS[0].vocabulary()
    for key, (kind, terms, seed) in tasks().items():
        if kind == "base" and len(terms) == 1:
            w = terms[0]
            draws[key] = [w, seed, draw(w, seed, 0, bank[w])[0] + 1]
    assert len(draws) == 256
    results = {}
    for model, poses in records.items():
        for group in ["all", "complete"]:
            counts = Counter()
            words = []
            names = sorted({k for rows in poses.values() for row in rows for k in row})
            for w, rows in poses.items():
                bucket = []
                for row in rows:
                    if group == "complete" and row[UNKNOWN][0] > 0:
                        continue
                    bucket.append([row.get(k, [0.0, 0.0, 0.0]) for k in names])
                    counts["poses"] += 1
                    counts["rival_larger"] += int(leader(row)[0] > row[TARGET][0])
                if bucket:
                    words.append(np.mean(bucket, 0))
            for w, _, j in draws.values():
                row = poses[w][j - 1]
                if group == "complete" and row[UNKNOWN][0] > 0:
                    continue
                counts["singles"] += 1
                counts["singles_rival_larger"] += int(leader(row)[0] > row[TARGET][0])
            mean = np.mean(words, 0)
            estimates = interval(
                np.array(words)[
                    :, [names.index(k) for k in [TARGET, OTHER, UNKNOWN]], :
                ]
            )
            results[model + "-" + group] = {
                "words": len(words),
                **counts,
                "mean": dict(zip(names, mean.tolist(), strict=True)),
                "interval": dict(zip([TARGET, OTHER, UNKNOWN], estimates, strict=True)),
            }
    return {"draws": draws, "results": results}


def main():
    traces = json.loads((ROOT / "maps.json").read_bytes())
    labels = defaultdict(dict)
    for uid, w, m in masks(trace_ids(traces)):
        labels[str(uid)][w] = m
    rows = classify(traces, labels)
    write("rival-rows", rows)
    result = summary(rows)
    write("rivals", result)
    for key, r in result["results"].items():
        print(
            key,
            {k: v for k, v in r.items() if isinstance(v, int)},
            sorted([(round(v[0], 4), k) for k, v in r["mean"].items()], reverse=True)[
                :6
            ],
            flush=True,
        )
    for key, (w, s, k) in list(result["draws"].items())[:6]:
        r = rows["previous"][w][k - 1]
        print(key, w, leader(r), r[TARGET][0], flush=True)


if __name__ == "__main__":
    main()
