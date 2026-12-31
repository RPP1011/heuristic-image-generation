"""All trials and two archives, with one background per trial in the offline editor."""

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from affinity.edits import png
from discovery.geometry import decode
from discovery.hidden import interval
from discovery.review import SET, tasks
from framing.report import FIELDS, measure
from quality.render import references

from .data import CACHE, ROOT
from .studio import MODELS, encode, programs, write


def worker(item):
    cv2.setNumThreads(1)
    key, (kind, terms, s) = item
    prompt = " ".join(terms)
    states = programs(prompt, s)
    if kind == "base":
        for m, z in zip(MODELS[1:], states[1:], strict=True):
            assert z == m.plan(prompt, s, lessons=False)
    files = []
    geometry = []
    for i, z in enumerate(states):
        if i:
            files.append((png(decode(z)), sum(len(g["parts"]) for g in z["groups"])))
        if kind == "pair":
            stripped = {
                **z,
                "groups": [z["groups"][0]]
                + [
                    {k: v for k, v in g.items() if k not in ("x", "y")}
                    for g in z["groups"][1:]
                ],
            }
            geometry.append(
                {
                    "without_xy": hashlib.sha256(
                        json.dumps(stripped, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "values": measure(z, terms[1]),
                }
            )
    return key, files, geometry, encode(item, states)


def summarize(records):
    pairs = defaultdict(list)
    for k, (kind, terms, s) in tasks().items():
        if kind == "pair":
            pairs[s].append(k)
    assert len(pairs) == 100
    units = []
    for a, b in pairs.values():
        assert all(
            x["without_xy"] == y["without_xy"]
            for x, y in zip(records[a], records[b], strict=True)
        )
        units.append([[t["values"] for t in records[key]] for key in (a, b)])
    data = np.array(units)
    values = data.mean(1)
    return {
        "methods": ["previous", "fixed", "regrouped"],
        "fields": FIELDS,
        "preserved_reversals": len(units),
        "correct": data[..., 0].sum((0, 1)).tolist(),
        "out_of_frame": (data[..., 4] > 0).sum((0, 1)).tolist(),
        "severe": (data[..., 11] > 0.25).sum((0, 1)).tolist(),
        "means": interval(values),
        "minus_prior": interval(values[:, 1:] - values[:, [0]]),
    }


def run():
    targets = MODELS[1:]
    for m in targets:
        references(m.ROOT, m.plan)
    suite = tasks()
    records = {}
    editor = {}
    with ExitStack() as stack:
        arcs = [
            stack.enter_context(ZipFile(m.ROOT / "images.zip", "w")) for m in targets
        ]
        manifests = [{} for _ in targets]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for key, files, geom, row in pool.map(worker, suite.items(), chunksize=2):
                for arc, manifest, (file, count) in zip(
                    arcs, manifests, files, strict=True
                ):
                    manifest[key] = {
                        "sha256": hashlib.sha256(file).hexdigest(),
                        "parts": count,
                    }
                    arc.writestr(ZipInfo(key + ".png"), file)
                if geom:
                    records[key] = geom
                editor[key] = row
                if len(editor) % 50 == 0:
                    print("render", len(editor), flush=True)
    for manifest, model in zip(manifests, targets, strict=True):
        assert set(manifest) == set(suite)
        (model.ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (ROOT / "geometry.json").write_text(json.dumps(summarize(records), indent=1) + "\n")
    (ROOT / "geometry-rows.json").write_text(json.dumps(records, indent=1) + "\n")
    order = {(tuple(t), s): k for k, (_, t, s) in suite.items()}
    ids = [
        order[(w,), s]
        for w in SET["words"] + list(SET["lessons"])
        for s in SET["seeds"]
    ]
    ids += [order[(a, r, b), s] for a, r, b, s in SET["pairs"]]
    assert len(set(ids)) == 520
    print(write([editor[k] for k in ids], CACHE))


if __name__ == "__main__":
    run()
