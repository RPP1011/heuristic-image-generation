"""Inspect weights at every occupied site. Ground truth is used only for scoring."""

import json
from collections import defaultdict

import cv2
import numpy as np

from consensus.data import CACHE as PRE_CACHE
from consensus.data import ROOT as PRIOR
from consensus.fusion import Q
from consensus.sites import check, surface, unpack
from discovery.hidden import interval
from discovery.review import SET
from distinctive.attribution import trace_ids
from knowledge.grounding import masks
from provenance.trace import digest

from .data import CACHE, ROOT
from .score import write
from .shape import MODELS


def collect():
    """Freeze evaluation bits for the experimental paths branch."""
    traces = json.loads((ROOT / "maps.json").read_bytes())
    labels = defaultdict(dict)
    for uid, w, m in masks(trace_ids(traces)):
        labels[str(uid)][w] = m
    data = {}
    for w, rows in traces.items():
        if w not in SET["words"]:
            continue
        for i, t in enumerate(rows["paths"]):
            with np.load(CACHE / "maps" / t["file"]) as f:
                sites, coeff = f["sites"], f["coeff"]
            assert digest(sites, coeff) == t["hash"]
            hits = np.zeros_like(sites, dtype=bool)
            known = []
            for j, uid in enumerate(t["source_ids"]):
                m = labels[uid].get(w)
                known.append(m is not None)
                if m is not None:
                    hits[j] = np.r_[m.ravel(), False][sites[j]]
            data[f"paths-{w}-{i}"] = np.packbits(np.column_stack([known, hits]), axis=1)
    np.savez_compressed(ROOT / "sites.npz", **data)


def read_poses():
    traces = json.loads((ROOT / "maps.json").read_bytes())
    checks = json.loads((ROOT / "evaluation.json").read_bytes())
    for model, name, folder, cache, key in [
        (MODELS[0], "previous", PRIOR, PRE_CACHE, "isolated"),
        (MODELS[2], "paths", ROOT, CACHE, "paths"),
    ]:
        bank = model.vocabulary()
        with np.load(folder / "sites.npz") as labels:
            for w, poses in traces.items():
                if w not in SET["words"]:
                    continue
                for i, t in enumerate(poses[name]):
                    with np.load(cache / "maps" / t["file"]) as f:
                        coeff = f["coeff"]
                        assert (
                            digest(f["sites"], coeff) == t["hash"]
                            and digest(coeff) == t["bands"]
                        )
                    inside = surface(bank, w, i)
                    hits, known = unpack(labels, key, w, i, inside)
                    check(hits, known, inside, checks[w][name][i]["values"])
                    mass = coeff / Q
                    expected = np.array(checks[w][name][i]["bands"])[:, 0]
                    np.testing.assert_allclose((mass * hits).sum(1).mean(1), expected)
                    core = cv2.erode(
                        inside.astype("u1"),
                        np.ones((9, 9), "u1"),
                        borderType=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    ).astype(bool)
                    assert core.sum() == t["inner"]
                    yield (
                        name,
                        w,
                        i,
                        inside,
                        core[inside],
                        hits,
                        known,
                        coeff,
                        t["source_ids"],
                    )


def stats(mass, hits, core, known):
    n = hits.sum(0)
    target = (mass * hits).sum(1)
    profile = mass.mean(-1)
    expected = profile @ hits.mean(1)
    per_band = np.stack(
        [
            target.mean(1),
            expected,
            target.mean(1) - expected,
            (target - target[0]).mean(1),
            (mass.argmax(1) == 0).mean(1),
            profile[:, 0],
        ],
        axis=1,
    )

    def region(c):
        if not c.any():
            return None
        return np.r_[
            (n[c] == 0).mean(), (n[c] == 3).mean(), target[:, c].mean(1)
        ].tolist()

    a, b = region(core), region(~core)
    return {
        "known": sum(known),
        "bands": per_band.tolist(),
        "core": a,
        "rim": b,
        "contrast": (np.array(a) - b).tolist() if a and b else None,
    }


def summary(records):
    comparison = {}
    for model, poses in records.items():
        for group in ["all", "complete"]:
            units = comparison[model + "-" + group] = {}
            for field in ["bands", "core", "rim", "contrast"]:
                means = []
                count = 0
                for rows in poses.values():
                    valid = [
                        row[field]
                        for row in rows
                        if row[field] is not None
                        and (group == "all" or row["known"] == 3)
                    ]
                    if valid:
                        means.append(np.mean(valid, 0))
                        count += len(valid)
                units[field] = {
                    "poses": count,
                    "words": len(means),
                    "mean": interval(np.stack(means)),
                }
    return {
        "bands": [
            "target",
            "mean_weights",
            "local_gain",
            "change_from_low",
            "first_largest",
            "first_mean",
        ],
        "regions": ["none", "all", "low", "middle", "fine"],
        "comparison": comparison,
    }


def run():
    collect()
    rows = {"previous": {}, "paths": {}}
    for name, w, i, _, core, hits, known, coeff, _ in read_poses():
        bucket = rows[name].setdefault(w, [])
        assert len(bucket) == i
        bucket.append(stats(coeff / Q, hits, core, known))
    write("band-rows", rows)
    data = summary(rows)
    write("bands", data)
    for name, rec in data["comparison"].items():
        print(name, np.round(np.array(rec["bands"]["mean"])[:, :, 0], 5), flush=True)
        for k in ["core", "rim", "contrast"]:
            print(k, rec[k]["poses"], np.round(np.array(rec[k]["mean"])[:, 0], 5))


if __name__ == "__main__":
    run()
