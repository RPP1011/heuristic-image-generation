"""Run all conditional interventions from prompt and seed, without any reader."""

import hashlib
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from confluence.code import decode
from confluence.data import ROOT as PRIOR
from confluence.field import quantize as base_quantize
from confluence.field import solve as base_solve
from confluence.trials import encode_png, inspect, pack, save
from discovery.hidden import interval
from discovery.review import tasks
from quality.report import collect

from .choice import quantize
from .data import OPTIONS, ROOT
from .field import condition, contrasts, solve, statistics
from .generate import constraints, plan, solve_program

FOLDERS = [ROOT / "detail", ROOT / "context", ROOT]


def program(x, fine, linked=False, trace=None):
    return {"tokens": quantize(x, fine, linked=linked, trace=trace).tolist()}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def edit(p):
    new = deepcopy(p)
    node = new["nodes"][-1]
    points = node["points"]
    rid = int(np.bincount([a[2] for a in points]).argmax())
    n = 0
    for pt in points:
        if pt[2] == rid:
            pt[0] += 12
            n += 1
    return new, rid, n


def job(args):
    cv2.setNumThreads(1)
    key, (kind, terms, seed), prior = args
    prompt = " ".join(terms)
    p, meta = constraints(prompt, seed)
    first, _ = constraints(prompt, seed, mode="prior")
    assert first["nodes"] == p["nodes"]
    if kind == "base":
        assert (p, meta) == constraints(prompt, seed, lessons=False)
    assert inspect(p, meta) == [1, 0, 0]
    assert (
        pack({k: v for k, v in first.items() if k != "method"}) == prior["observations"]
    )
    initial, _ = base_solve(first)
    prev = {"tokens": base_quantize(initial).tolist()}
    assert pack(prev) == prior["code"]
    assert sha(encode_png(decode(prev))) == prior["sha256"]
    evidence = contrasts(p["nodes"])
    detail = program(initial, condition(initial, evidence))
    x, _ = solve(p)
    fine = condition(x, evidence)
    exact = program(x, fine)
    trace = []
    linked = program(x, fine, True, trace)
    assert (np.diff(trace) <= 1e-7).all()
    assert all(
        v["pose"] == s[1] and pack(n["points"]) == s[2]
        for v, n, s in zip(meta["entities"], p["nodes"], prior["subjects"], strict=True)
    )
    # Reverse constraints and all rows. The only two statistics read by
    # the solver must be identical before checking an independent replay.
    rev = deepcopy(p)
    rev["nodes"].reverse()
    for node in rev["nodes"]:
        node["points"].reverse()
    for a, b in zip(
        [*statistics(p["nodes"]), *evidence],
        [*statistics(rev["nodes"]), *contrasts(rev["nodes"])],
        strict=True,
    ):
        assert np.array_equal(a, b)
    assert solve_program(rev) == linked
    codes = [prev, detail, exact, linked]
    records = []
    for mode, old, z in zip(OPTIONS[1:], codes[:3], codes[1:], strict=True):
        pic = decode(z)
        raw = encode_png(pic)
        v = np.array(z["tokens"]) != np.array(old["tokens"])
        if mode == "linked":
            assert not v[..., :3].any()
        record = {
            **prior,
            "code": pack(z),
            "observations": pack(
                {**(first if mode == "detail" else p), "method": mode}
            ),
            "sha256": sha(raw),
            "changes": [
                int(v.any(2).sum()),
                int(v[..., :3].any(2).sum()),
                int(v[..., 3].sum()),
                int(v[..., 4].sum()),
            ],
            "full_moments": int(evidence[0].sum()),
        }
        records.append((record, raw))
    new, rid, n = edit(p)
    after = solve_program(new)
    edited = decode(after)
    changed = (edited != pic).any(2)
    sibling = np.zeros_like(changed)
    if len(p["nodes"]) > 1:
        active = statistics(p["nodes"][:-1])[0][..., 0] > 0
        sibling = active.reshape(64, 2, 64, 2).any((1, 3)).repeat(4, 0).repeat(4, 1)
    assert changed.any()
    raw = encode_png(edited)
    row = {
        "region": rid,
        "landmarks": n,
        "dx": 12,
        "pixels": int(changed.sum()),
        "other_blocks": int(sibling.sum()),
        "changed_other": int((changed & sibling).sum()),
        "objective": trace,
        "sha256": sha(raw),
    }
    return key, records, row, raw


def references():
    spec = json.loads(Path("quality/reference.json").read_text())
    records = []
    for i, r in enumerate(spec["prompts"]):
        for seed in spec["seeds"]:
            entry = {"row": i + 1, "seed": seed, "prompt": r["text"]}
            try:
                z = plan(r["text"], seed)
            except ValueError as exc:
                entry["unsupported"] = str(exc)
            else:
                entry["png"] = f"ref-{i + 1}-{seed}.png"
                (ROOT / entry["png"]).write_bytes(encode_png(decode(z)))
            records.append(entry)
    assert len(records) == 32
    save(ROOT, "references", records)


def paired(old, now):
    with np.load(old / "stats.npz") as x, np.load(now / "stats.npz") as y:
        assert np.array_equal(x["ids"], y["ids"])
        groups = defaultdict(lambda: defaultdict(list))
        specs = tasks()
        for key, a, b in zip(
            x["ids"], x["values"][:, 1], y["values"][:, 1], strict=True
        ):
            kind, terms, seed = specs[key]
            groups[kind][seed if kind == "pair" else terms[0]].append(b - a)
    return {
        k: interval(np.stack([np.mean(v, 0) for v in by_word.values()]))
        for k, by_word in groups.items()
    }


def run():
    for f in FOLDERS:
        f.mkdir(exist_ok=True, parents=True)
    prior = json.loads((PRIOR / "manifest.json").read_text())
    jobs = [(k, v, prior[k]) for k, v in tasks().items()]
    references()
    manifests = [{} for _ in FOLDERS]
    edits = {}
    with (
        ExitStack() as stack,
        ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool,
    ):
        arcs = [stack.enter_context(ZipFile(f / "images.zip", "w")) for f in FOLDERS]
        archive = stack.enter_context(ZipFile(ROOT / "edits.zip", "w"))
        for key, records, row, raw in pool.map(job, jobs, chunksize=2):
            for manifest, arc, (r, content) in zip(
                manifests, arcs, records, strict=True
            ):
                manifest[key] = r
                arc.writestr(ZipInfo(key + ".png"), content)
            archive.writestr(ZipInfo(key + ".png"), raw)
            edits[key] = row
            if len(edits) % 40 == 0:
                print(len(edits), flush=True)
    save(ROOT, "edits", edits)
    for folder, manifest in zip(FOLDERS, manifests, strict=True):
        reversals = defaultdict(list)
        for row in manifest.values():
            if row["kind"] == "pair":
                reversals[row["seed"]].append(row)
        assert len(reversals) == 100 and all(
            len(rs) == 2
            and rs[0]["subjects"] == rs[1]["subjects"]
            and rs[0]["setting"] == rs[1]["setting"]
            for rs in reversals.values()
        )
        save(folder, "manifest", manifest)
        save(folder, "quality", collect(folder, PRIOR))
    save(
        ROOT,
        "incremental",
        {
            "context_minus_detail": paired(FOLDERS[0], FOLDERS[1]),
            "linked_minus_context": paired(FOLDERS[1], FOLDERS[2]),
        },
    )


if __name__ == "__main__":
    run()
