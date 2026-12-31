"""Scoring-only upper bounds on stored programs. No predictions use reference labels."""

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .fetch import ROOT
from .local import FILE, Local
from .local_study import compare
from .partition import partition
from .persist_eval import REPORT, questions
from .range_program import decode
from .rotate_data import split
from .rotor import unpack_rotation
from .selection import SUBSETS, expand, overlap_scores, transport

DEST = Path("run/assembly_persist_audit.json")


def oracle(groups, mask, chosen):
    """Best single piece and best union from the same five addresses."""
    scores = overlap_scores(groups, mask)
    single = scores[(1 << np.arange(5)) - 1]
    best = int(np.argmax(scores))
    return {
        "clicked": float(single[chosen]),
        "single": float(single.max()),
        "including": float(scores[SUBSETS[:, chosen].astype(bool)].max()),
        "union": float(scores[best]),
        "best_piece": int(single.argmax()),
        "mask": best + 1,
    }


def inspect(model, p, seg, row):
    t = split(row["id"], p)
    src, ref = p[t.source_ids], p[t.reference_ids]
    args = src, ref, seg[t.source_ids], seg[t.reference_ids]
    c = row["codes"]
    pose = unpack_rotation(bytes.fromhex(c["pose"]))
    old, first = decode(model, bytes.fromhex(c["source"]))
    xyz, ids = decode(model, bytes.fromhex(c["refresh"]))
    old_index = np.argsort(c["update"]["old_to_new"])[ids]
    bands = partition(old)
    fresh = cKDTree(xyz)
    source = first[cKDTree(old).query(ref)[1]]
    aligned = old_index[fresh.query(ref @ t.rotation @ pose.T)[1]]
    correct = old_index[fresh.query(ref)[1]]
    out = {"id": row["id"]}
    for name in ("components", "semantic"):
        targets, _ = questions(*args, components=name == "components")
        results = []
        for (_, _, mask), question in zip(targets, row[name], strict=True):
            group = question["source"]
            proposed = expand(first, bands, question["snap"])
            scores = oracle(aligned, mask, group)
            scores.update(
                expand=float(overlap_scores(aligned, mask)[proposed - 1]),
                source_mask=proposed,
                updated_mask=transport(proposed, c["update"]["old_to_new"]),
            )
            np.testing.assert_allclose(scores["clicked"], question["scores"]["refresh"])
            scores.update(
                source=oracle(source, mask, group)["clicked"],
                corrected=oracle(correct, mask, group)["clicked"],
                piece=group,
            )
            results.append(scores)
        out[name] = results
    return out


def main():
    with np.load(FILE) as w:
        model = Local(w)
    output = {}
    with h5py.File(ROOT / "test0.h5") as f:
        for mode, data in json.loads(REPORT.read_text()).items():
            rows = [
                inspect(model, f["data"][r["id"]], f["seg"][r["id"]], r)
                for r in data["cases"]
            ]
            stats = {}
            for key in ("components", "semantic"):
                scores = {
                    method: [
                        float(np.mean([q[method] for q in r[key]]))
                        for r in rows
                        if r[key]
                    ]
                    for method in (
                        "source",
                        "clicked",
                        "corrected",
                        "expand",
                        "single",
                        "including",
                        "union",
                    )
                }
                stats[key] = compare(scores, "clicked")
                print(
                    mode, key, {k: round(x["mean"], 4) for k, x in stats[key].items()}
                )
            output[mode] = {"summary": stats, "cases": rows}
    DEST.write_text(json.dumps(output, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
