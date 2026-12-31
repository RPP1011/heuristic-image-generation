"""Run every scene for every encoder, with fixed solver and decoder."""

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
from confluence.trials import encode_png, inspect, pack, save
from discovery.review import tasks
from harmonics.data import ROOT as PRIOR
from harmonics.field import contrasts, statistics
from harmonics.trials import edit, paired, sha
from quality.report import collect

from .data import MODES, ROOT
from .generate import constraints, plan, solve_program

FOLDERS = [ROOT / "local", ROOT / "aligned", ROOT]


def job(args):
    cv2.setNumThreads(1)
    key, (kind, terms, seed), prior = args
    prompt = " ".join(terms)
    first, _ = constraints(prompt, seed, mode="previous")
    assert pack(first) == prior["observations"]
    base = solve_program(first)
    assert (
        pack(base) == prior["code"] and sha(encode_png(decode(base))) == prior["sha256"]
    )
    records = []
    for mode in MODES[1:]:
        p, meta = constraints(prompt, seed, mode=mode)
        assert (
            first["ambient"] == p["ambient"] and meta["environment"] == prior["setting"]
        )
        if kind == "base":
            assert (p, meta) == constraints(prompt, seed, False, mode=mode)
        rev = deepcopy(p)
        rev["nodes"].reverse()
        for node in rev["nodes"]:
            node["points"].reverse()
        for func in (statistics, contrasts):
            for a, b in zip(func(p["nodes"]), func(rev["nodes"]), strict=True):
                assert np.array_equal(a, b)
        z = solve_program(p)
        if mode == "leader":
            assert z == solve_program(rev)
        pic = decode(z)
        raw = encode_png(pic)
        subjects = [
            [v["noun"], v["pose"], pack(n["points"])]
            for v, n in zip(meta["entities"], p["nodes"], strict=True)
        ]
        assert [s[:2] for s in subjects] == [s[:2] for s in prior["subjects"]]
        r = {
            "kind": kind,
            "terms": terms,
            "seed": seed,
            "code": pack(z),
            "observations": pack(p),
            "shape": inspect(p, meta),
            "sha256": sha(raw),
            "subjects": subjects,
            "setting": meta["environment"],
            "changed_tokens": int(
                (np.array(z["tokens"]) != base["tokens"]).any(2).sum()
            ),
        }
        records.append((r, raw))
    new, rid, n = edit(p)
    edited = decode(solve_program(new))
    changed = (edited != pic).any(2)
    sibling = np.zeros_like(changed)
    if len(p["nodes"]) > 1:
        active = statistics(p["nodes"][:-1])[0][..., 0] > 0
        sibling = active.reshape(64, 2, 64, 2).any((1, 3)).repeat(4, 0).repeat(4, 1)
    raw = encode_png(edited)
    row = {
        "region": rid,
        "landmarks": n,
        "dx": 12,
        "pixels": int(changed.sum()),
        "other_blocks": int(sibling.sum()),
        "changed_other": int((changed & sibling).sum()),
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


def run():
    for f in FOLDERS:
        f.mkdir(exist_ok=True, parents=True)
    prior = json.loads((PRIOR / "manifest.json").read_text())
    jobs = [(k, v, prior[k]) for k, v in tasks().items()]
    references()
    manifests = [{} for _ in FOLDERS]
    edits = {}
    sample = set(sorted(tasks())[:6])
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
            if key in sample:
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
            "aligned_minus_local": paired(FOLDERS[0], FOLDERS[1]),
            "leader_minus_aligned": paired(FOLDERS[1], FOLDERS[2]),
            "leader_minus_previous": paired(PRIOR, ROOT),
        },
    )


if __name__ == "__main__":
    run()
