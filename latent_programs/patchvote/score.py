"""Test frozen cue assignments and the separate effect of memory on pose construction."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from claims.data import PANELS
from consensus.fusion import Q
from discovery.hidden import interval
from distinctive.attribution import report, trace_ids
from integrity.data import ROOT as PRIOR
from integrity.score import read
from knowledge.grounding import masks
from paths import rivals
from provenance.evaluate import votes
from provenance.trace import digest

from .data import CACHE, PANEL, ROOT
from .features import BASE, WORDS
from .render import NAMES
from .vote import METHODS, VOTE


def write(name, what):
    import orjson

    (ROOT / (name + ".json")).write_bytes(
        orjson.dumps(what, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n"
    )


def rows(split):
    with np.load(ROOT / (split + "-votes.npz")) as f:
        assert f["classes"].tolist() == WORDS and f["methods"].tolist() == METHODS
        uid, word, positions = f["ids"], f["words"], f["positions"]
        fields = np.full((len(word), len(WORDS), len(METHODS)), np.nan)
        fields[f["rows"], f["cols"]] = f["votes"]
    groups = defaultdict(list)
    for i, u in enumerate(uid.tolist()):
        groups[u].append(i)
    for k, v in groups.items():
        for a, b in combinations(v, 2):
            w, t = WORDS.index(word[a]), WORDS.index(word[b])
            assert w != t
            difference = (fields[a, w] + fields[b, t]) - (fields[a, t] + fields[b, w])
            assert np.isfinite(difference).all()
            same = np.array_equal(positions[a], positions[b])
            if same:
                np.testing.assert_allclose(difference, 0, atol=1e-6)
            yield [
                k,
                w,
                t,
                bool(same),
                (
                    (np.sign(difference) * 0.5 + 0.5)
                    if not same
                    else np.full(len(METHODS), 0.5)
                ).tolist(),
            ]


def summarize(records):
    sections = {}
    for name, counts in [
        ("all", {0, 1, 2}),
        ("original", {0}),
        ("any_lesson", {1, 2}),
        ("both_lessons", {2}),
    ]:
        groups = defaultdict(list)
        identical = 0
        for k, w, t, same, values in records:
            if int(w >= BASE) + int(t >= BASE) in counts:
                groups[k].append(values)
                identical += int(same)
        if not groups:
            continue
        a = np.stack([np.mean(items, 0) for items in groups.values()])
        delta = np.array(interval(a[:, [VOTE]] - a))
        mean = interval(a)
        passed = bool(mean[VOTE][1] > 0.5 and (delta[[3, 4, 5, 7], 1] > 0).all())
        sections[name] = {
            "photos": len(a),
            "pairs": sum(map(len, groups.values())),
            "same": identical,
            "methods": METHODS,
            "means": mean,
            "balanced_minus": delta.tolist(),
            "passed": passed,
        }
    return sections


def assignments():
    for split in [*PANELS, PANEL]:
        records = list(rows(split))
        result = summarize(records)
        write(split + "-pairs", records)
        write(split + "-scores", result)
        print(
            split,
            result["all"]["pairs"],
            np.round(np.array(result["all"]["means"])[:, 0], 4),
            result["all"]["passed"],
            flush=True,
        )


def generation():
    traces = read(ROOT / "maps.json")
    labels = defaultdict(dict)
    for uid, w, m in masks(trace_ids(traces)):
        labels[str(uid)][w] = m
    records = {}
    for w, prior in read(PRIOR / "evaluation.json").items():
        rows = []
        for t in traces[w]["memory"]:
            with np.load(CACHE / "maps" / t["file"]) as f:
                sites, coeff = f["sites"], f["coeff"]
            assert digest(sites, coeff) == t["hash"] and digest(coeff) == t["bands"]
            assert (
                (coeff.sum(1) == Q).all()
                and coeff.min() > 0
                and coeff.max() <= Q * 0.65
            )
            e = [
                votes(w, t["source_ids"], sites, v / Q, labels).tolist() for v in coeff
            ]
            rows.append(
                {
                    "values": e[0],
                    "bands": [v[8:12] for v in e],
                    "poses": 1,
                    "singles": t["singles"],
                    "pairs": t["pairs"],
                }
            )
        records[w] = {
            "previous": prior["previous"],
            "aligned": prior["aligned"],
            "memory": rows,
        }
    write("evaluation", records)
    result = report(records, traces, methods=NAMES)
    write("audit", result)
    for key, v in result["poses"].items():
        print(key, np.round(np.array(v["means"])[[8, 9, 11, 15], 0], 4), flush=True)
    new = rivals.classify(
        traces, labels, evaluation=records, folders=[("memory", CACHE)]
    )
    old = read(PRIOR / "rival-rows.json")
    data = {k: old[k] for k in NAMES[:2]} | new
    write("rival-rows", data)
    write("rivals", rivals.summary(data))


if __name__ == "__main__":
    import sys

    if "--generation" in sys.argv:
        generation()
    else:
        assignments()
