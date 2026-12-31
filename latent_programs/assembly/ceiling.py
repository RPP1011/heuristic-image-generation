"""A diagnostic with scoring labels. No output from this module enters generation."""

import json
from pathlib import Path

import h5py
import numpy as np

from .fetch import ROOT
from .partition import partition
from .pose_transfer import REPORT, iou
from .rotate_data import split


def best_interval(values, mask):
    """Restrict endpoints to occupied target heights. Include equal values together."""
    bins, labels = np.unique(values, return_inverse=True)
    hits = np.bincount(labels, weights=mask.astype(float))
    fp = np.bincount(labels) - hits

    def totals(count):
        run = np.r_[0.0, count.cumsum()]
        active = np.flatnonzero(hits)
        return run[active + 1][None, :] - run[active][:, None]

    values = np.triu(totals(hits) / (mask.sum() + np.maximum(0, totals(fp))))
    i, j = np.unravel_index(values.argmax(), values.shape)
    return float(values[i, j]), bins[np.flatnonzero(hits)[[i, j]]].tolist()


def main():
    rows = json.loads(REPORT.read_text())["cases"]
    out = []
    with h5py.File(ROOT / "test0.h5") as f:
        for row in rows:
            i = row["id"]
            points = f["data"][i]
            ids = split(i, points).reference_ids
            xyz = points[ids]
            labels = f["seg"][i][ids]
            parts = partition(xyz)
            queries = []
            for click in row["clicks"]:
                mask = labels == click["label"]
                choices = [best_interval(v, mask) for v in xyz.T]
                queries.append(
                    {
                        "label": click["label"],
                        "axis_iou": [x[0] for x in choices],
                        "intervals": [x[1] for x in choices],
                        "best_cut": max(iou(parts == k, mask) for k in range(3)),
                    }
                )
            out.append({"id": i, "queries": queries})
    values = np.array(
        [
            np.mean(
                [
                    [q["best_cut"], *q["axis_iou"], max(q["axis_iou"])]
                    for q in r["queries"]
                ],
                axis=0,
            )
            for r in out
        ]
    )
    summary = dict(
        zip(
            ("best_group", "x", "y", "z", "any_axis"),
            values.mean(0).tolist(),
            strict=True,
        )
    )
    summary["below_half_y"] = sum(
        q["axis_iou"][1] < 0.5 for r in out for q in r["queries"]
    )
    print(summary)
    Path("run/assembly_ceiling.json").write_text(
        json.dumps({"summary": summary, "cases": out}, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
