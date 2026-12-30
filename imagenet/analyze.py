"""Paired diagnostic counts for the two saved runs. No fitting or tuning."""

import json, csv
from pathlib import Path
import numpy as np
from check import counts


def paired(a, b):
    wins = int((~a & b).sum())
    losses = int((a & ~b).sum())
    diff = (wins - losses) / len(a)
    sd = (((wins + losses) / len(a) - diff**2) / len(a)) ** 0.5
    return dict(
        wins=wins,
        losses=losses,
        change_pp=100 * diff,
        paired_95_pp=[100 * (diff - 1.96 * sd), 100 * (diff + 1.96 * sd)],
    )


def correct(pred, y):
    mask = pred == y[:, None]
    return mask[:, 0], mask.any(1)


def report():
    assert counts() == json.load(open("scores.json"))
    current = np.load("new_rows.npz")
    earlier = np.load("prior_rows.npz")
    truth = current["truth"]
    assert np.array_equal(earlier["truth"], truth)
    before = correct(earlier["final"], truth)
    raw = correct(current["uncalibrated"], truth)
    final = correct(current["final"], truth)
    r = {}
    for name, a, b in [
        ("total", before, final),
        ("first_pass", before, raw),
        ("reranking", raw, final),
    ]:
        r[name] = {k: paired(x, y) for k, x, y in zip(["top1", "top5"], a, b)}

    def tally(a):
        return np.bincount(truth[a], minlength=1000)

    labels = json.load(open("labels.json"))
    vals = np.stack(
        [
            tally(a)
            for a in (
                *before,
                *raw,
                *final,
                ~before[0] & final[0],
                before[0] & ~final[0],
            )
        ],
        axis=1,
    )
    with open("classes.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "class_id",
                "wordnet",
                "name",
                "old_1",
                "old_5",
                "first_pass_1",
                "first_pass_5",
                "new_1",
                "new_5",
                "top1_wins",
                "top1_losses",
            ]
        )
        for i, row in enumerate(vals):
            wr.writerow([i, *labels[i], *row])
    change = vals[:, 4] - vals[:, 0]
    r["top1_classes"] = dict(
        better=int((change > 0).sum()),
        tied=int((change == 0).sum()),
        worse=int((change < 0).sum()),
    )
    r["rank_counts"] = [int(k) for k in (current["final"] == truth[:, None]).sum(0)]
    r["outside_top5"] = len(truth) - sum(r["rank_counts"])
    assert sum(r["top1_classes"].values()) == 1000
    Path("paired.json").write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    report()
