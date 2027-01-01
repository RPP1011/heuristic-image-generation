"""Audit source coverage against fixed subdivisions and hidden input blocks."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from .catalog import ROOT, compact
from .faces import AXES, analyze, attach, cut
from .grounding import check_source
from .library import Library
from .observe import Observer, read_image
from .residual import reverse_map


def photo(uid):
    return read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png")


def init():
    global reader
    reader = Observer(Library())


def encode(job):
    uid, path = job
    z, meta = reader.encode(photo(uid), refine_frames=False)
    path.write_text(json.dumps([z, meta["source"]]))


def boundary_probe(rgb, source, structure, free):
    """On pairs of unseen neighbors crossing a retained cut, check the sign
    of strong local contrast. No additional area credit for these edges."""
    x, y, r, b = source["content_box"]
    u, v, w, h = source["scene_viewport"]
    yy, xx = np.where(free)
    hold = ((xx - x) // 4 + 2 * ((yy - y) // 4)) % 5 == 0
    yy, xx = yy[hold], xx[hold]
    xy = np.column_stack(
        (u + (xx - x + 0.5) * w / (r - x), v + (yy - y + 0.5) * h / (b - y))
    )
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[yy, xx, 0].astype(float) * 100 / 255
    cells = np.ones(len(yy), int)

    polys = {1: np.array([[u, v], [u + w, v], [u + w, v + h], [u, v + h]])}
    for i, k, step in structure.get("cuts", []):
        poly = polys.pop(i)
        polys[i * 2], polys[i * 2 + 1] = cut(poly, k, step)
        n = AXES[k % 16]
        d = poly @ n
        ids = np.where(cells == i)[0]
        cells[ids] = 2 * i + (xy[ids] @ n >= d.min() + np.ptp(d) * step / 32)
    positions = np.full(free.shape, -1)
    positions[yy, xx] = np.arange(len(yy))
    a = np.r_[positions[1:].ravel(), positions[:, 1:].ravel()]
    b = np.r_[positions[:-1].ravel(), positions[:, :-1].ravel()]
    keep = (a >= 0) & (b >= 0)
    a, b = a[keep], b[keep]
    strong = np.abs(lab[a] - lab[b]) >= 10
    across = cells[a] != cells[b]
    # Collapse a pair to its earliest common parent. Each polarity is
    # read directly from the retained program, independent of inlier spans.
    a, b = a[strong & across], b[strong & across]
    ca, cb = cells[a], cells[b]
    signed = {i: (k >= 16) for i, k, _ in structure.get("cuts", [])}
    correct = 0
    for i, j, lighter in zip(ca, cb, lab[a] > lab[b]):
        while i // 2 != j // 2:
            if i > j:
                i //= 2
            else:
                j //= 2
        correct += int(
            lighter == (signed[i // 2] if i % 2 == 0 else not signed[i // 2])
        )
    return {
        "correct": correct,
        "strong": len(a),
        "across": int(across.sum()),
        "pairs": int(keep.sum()),
        "all_strong": int(strong.sum()),
    }


def row(job):
    uid, path = job
    rgb = photo(uid)
    z, source = json.loads(path.read_bytes())
    check_source(source, z)
    l, t, r, b = source["content_box"]
    total = (r - l) * (b - t)
    results = {}
    free = reverse_map(source)
    initial = int(free.sum())
    for n, regular in [
        (16, False),
        (32, False),
        (64, False),
        (64, True),
        (128, False),
        (128, True),
        (256, True),
    ]:
        results[("grid" if regular else "parts") + str(n)] = analyze(
            rgb, source, n, regular
        )[2]
    shuffled = rgb.copy()
    shuffled[free] = np.random.default_rng(67).permutation(shuffled[free])

    control = {**source, "rgb_sha256": sha256(shuffled.tobytes()).hexdigest()}
    results["scrambled"] = analyze(shuffled, control, 256)[2]
    before = len(compact(z).encode())
    results["parts256"] = attach(rgb, z, source, 256)
    after = len(compact(z).encode())
    gaps = reverse_map(source)
    assert results["parts256"]["unclaimed"] == int(gaps.sum())
    grad = np.hypot(*np.gradient(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)))
    diagnostics = boundary_probe(rgb, source, z["structure"], free)
    diagnostics.update(
        unmapped_gradient=float(grad[gaps].sum()),
        surface_gradient=float(grad[free & ~gaps].sum()),
    )
    return {
        "uid": uid,
        "total": total,
        "initial": initial,
        "base_bytes": before,
        "bytes": after,
        "results": results,
        "diagnostics": diagnostics,
    }


def summary(rows):
    total = sum(r["total"] for r in rows)
    summary = {
        "images": len(rows),
        "pixels": total,
        "initial": sum(r["initial"] for r in rows) / total,
        "median_bytes": float(np.median([r["bytes"] for r in rows])),
        "median_base_bytes": float(np.median([r["base_bytes"] for r in rows])),
    }
    for key in rows[0]["results"]:
        counts = sum((Counter(r["results"][key]) for r in rows), Counter())
        summary[key] = {
            "unmapped": counts["unclaimed"] / total,
            "held_out_inliers": counts["hits"] / counts["held"],
            "mean_cells": counts["cells"] / len(rows),
        }
    d = sum((Counter(r["diagnostics"]) for r in rows), Counter())
    gaps = sum(r["results"]["parts256"]["unclaimed"] for r in rows)
    summary["diagnostics"] = {
        "strong_across": d["strong"] / d["across"],
        "strong_elsewhere": (d["all_strong"] - d["strong"])
        / (d["pairs"] - d["across"]),
        "correct_polarity": d["correct"] / d["strong"],
        "pairs_across": d["across"],
        "strong_pairs_across": d["strong"],
        "unmapped_gradient": d["unmapped_gradient"] / gaps,
        "surface_gradient": d["surface_gradient"]
        / (sum(r["initial"] for r in rows) - gaps),
    }
    indices = np.random.default_rng(17).integers(0, len(rows), (5000, len(rows)))
    pixels = np.array([r["total"] for r in rows])[indices].sum(1)
    delta = np.array(
        [
            r["results"]["grid256"]["unclaimed"] - r["results"]["parts256"]["unclaimed"]
            for r in rows
        ]
    )
    summary["bootstrap_95pct_gain_over_grid"] = np.percentile(
        delta[indices].sum(1) / pixels, [2.5, 97.5]
    ).tolist()
    return summary


def serialize(report):
    # Keep aggregate metrics readable and each per-photo record on one line.
    head = json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2)
    records = ",\n    ".join(compact(r) for r in report["records"])
    return head[:-2] + ',\n  "records": [\n    ' + records + "\n  ]\n}\n"


def main():
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("maps", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--workers", type=int, default=3)
    args = c.parse_args()
    args.maps.mkdir(exist_ok=True, parents=True)
    ids = [
        a["uid"]
        for a in json.loads((ROOT / "run/vocab_evidence/evaluation.json").read_bytes())[
            "test"
        ]
    ]
    audit = {
        a["uid"]
        for a in json.loads(
            (ROOT / "run/shared_vocab/structure_audit.json").read_bytes()
        )[:36]
    }
    jobs = [(uid, args.maps / f"{uid}.json") for uid in ids]
    missing = [job for job in jobs if not job[1].exists()]
    if missing:
        with Pool(args.workers, initializer=init) as pool:
            pool.map(encode, missing)
    with Pool(args.workers) as pool:
        rows = list(pool.imap(row, jobs))
    out = {
        "audit": summary([r for r in rows if r["uid"] in audit]),
        "all": summary(rows),
        "remaining": summary([r for r in rows if r["uid"] not in audit]),
        "records": rows,
    }
    args.out.write_text(serialize(out))
    print(out["audit"], out["all"])


if __name__ == "__main__":
    main()
