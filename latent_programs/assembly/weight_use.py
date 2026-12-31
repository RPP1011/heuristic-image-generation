"""Read-only empirical usage audit of the saved assembly indices and weights."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from .program import WEIGHTS, K, N, P, pack


def usage(index):
    counts = np.stack([np.bincount(column, minlength=K) for column in index.T])
    p = counts / len(index)
    h = -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=1)
    first = p.argmax(axis=1)
    rare = (counts >= 1) & (counts <= 5)
    return {
        "rows": len(index),
        "distinct_rows": len(np.unique(index, axis=0)),
        "options": int(counts.size),
        "never": int((counts == 0).sum()),
        "once": int((counts == 1).sum()),
        "one_to_five": int(rare.sum()),
        "rare_assignments": int(counts[rare].sum()),
        "marginal_bits_sum": float(h.sum()),
        "median_effective_options": float(np.median(2**h)),
        "slots_at_least_half": int((p.max(1) >= 0.5).sum()),
        "slots_at_least_80pct": np.flatnonzero(p.max(1) >= 0.8).tolist(),
        "slots": [
            {
                "slot": i,
                "counts": counts[i].tolist(),
                "mode": int(first[i]),
                "mode_share": float(p[i, first[i]]),
                "bits": float(h[i]),
                "effective_options": float(2 ** h[i]),
            }
            for i in range(P)
        ],
    }


def partitions(report, groups):
    disconnected = []
    for i, slot in enumerate(report["slots"]):
        ids, k = label((groups == i).reshape((N,) * 3))
        slot["face_components_cells"] = np.bincount(ids.ravel())[1:].tolist()
        if k > 1:
            disconnected.append(i)
    report["disconnected_slots"] = disconnected


def spatial(weights, kind, index, report):
    """Average per-shape sampling probabilities, without drawing points."""
    if kind == "linear":
        basis = weights["basis"].astype("f") * weights["scale"][:, None]
        mean = weights["mean"].astype("f") / 255
        low, step = weights["low"], weights["step"]
    else:
        groups = weights[kind + "_map"]
        partitions(report, groups)
        cells = np.argsort(groups, kind="stable").reshape(P, -1)
        bank = weights[kind + "_bank"].astype("f") / 255
    location = np.zeros(N**3)
    nonzero = 0
    for start in range(0, len(index), 64):
        codes = index[start : start + 64]
        if kind == "linear":
            # Match the integer dtype of program.unpack in Linear.decode.
            fields = np.maximum(0, mean + (low + step * codes.astype(np.int64)) @ basis)
        else:
            fields = np.empty((len(codes), N**3), "f")
            fields[:, cells] = bank[np.arange(P), codes]
        nonzero += np.count_nonzero(fields)
        mass = np.square(fields, dtype=float)
        np.square(mass, out=mass)
        mass /= mass.sum(axis=1)[:, None]
        location += mass.sum(axis=0)
    location /= len(index)
    assert np.isclose(location.sum(), 1)
    report["mean_nonzero_fraction"] = float(nonzero / (len(index) * N**3))
    report["heaviest_quarter_cell_mass"] = float(
        np.sort(location)[-len(location) // 4 :].sum()
    )
    if kind != "linear":
        share = location[cells].sum(axis=1)
        for slot, value in zip(report["slots"], share, strict=True):
            slot["sampling_share"] = float(value)
        report["top_eight_share"] = float(np.sort(share)[-8:].sum())
        report["bottom_eight_share"] = float(np.sort(share)[:8].sum())


def trace(weights, report):
    """Most concentrated slot. Compare its mode to its first singleton."""
    slot = max(report["slots"], key=lambda row: row["mode_share"])
    i = slot["slot"]
    cells = np.flatnonzero(weights["learned_map"] == i)
    index = weights["learned_index"]
    examples = []
    for q in (slot["mode"], slot["counts"].index(1)):
        row = int(np.flatnonzero(index[:, i] == q)[0])
        values = weights["learned_bank"][i, q]
        peak = int(values.argmax())
        examples.append(
            {
                "option": q,
                "count": slot["counts"][q],
                "example_row": row,
                "program_hex": pack(index[row]).hex(),
                "nonzero": int(np.count_nonzero(values)),
                "max_byte": int(values[peak]),
                "bank_offset": peak,
                "xyz": list(map(int, np.unravel_index(cells[peak], (N,) * 3))),
            }
        )
    return {"slot": i, "options": examples}


def main():
    result = {"sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()}
    with np.load(WEIGHTS) as weights:
        for kind in ("learned", "grid", "linear"):
            index = weights[kind + "_index"]
            report = usage(index)
            spatial(weights, kind, index, report)
            result[kind] = report
        result["example"] = trace(weights, result["learned"])
    Path("run/assembly_weight_use.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
