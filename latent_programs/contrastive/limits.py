"""How much of the object can any of these boundary switches possibly recover?

Retrospective evaluation only. Never select a rule or a picture for a generator.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson

from discovery.hidden import interval

from .data import ROOT
from .scale.data import PANELS
from .scale.data import ROOT as SWITCH

COLUMNS = (
    "baseline",
    "best_whole",
    "best_cells",
    "baseline_recall",
    "max_recall",
    "unreachable_fraction",
    "unavoidable_excess_over_target",
    "all_below_point_one",
    "no_contact",
)


def limits(target, candidates):
    """Exact overlap ceilings. A cell can change only when the rules disagree."""
    union = candidates.any(axis=0)
    common = candidates.all(axis=0)
    n = int(target.sum())
    hit = (union & target).sum()
    extra = (common & ~target).sum()
    scores = (candidates & target).sum((1, 2)) / (candidates | target).sum((1, 2))
    return [
        float(scores[0]),
        float(scores.max()),
        float(hit / (n + extra)),
        float((candidates[0] & target).sum() / n),
        float(hit / n),
        float(1 - hit / n),
        float(extra / n),
        float(scores.max() < 0.1),
        float(hit == 0),
    ]


def summarize(rows):
    buckets = defaultdict(lambda: defaultdict(list))
    by_word = defaultdict(list)
    for uid, w, n, result in rows:
        for group in ("all", "small" if n < 64 else "medium" if n < 256 else "large"):
            buckets[group][uid].append(result)
        by_word[w].append(result)
    out = {}
    for key, bins in buckets.items():
        values = np.stack([np.mean(r, axis=0) for r in bins.values()])
        out[key] = {
            "photos": len(bins),
            "pairs": sum(map(len, bins.values())),
            "means": interval(values),
            "whole_gain": interval(values[:, 1] - values[:, 0]),
            "cell_gain": interval(values[:, 2] - values[:, 0]),
        }
    out["words"] = {
        w: {"pairs": len(entries), "means": np.mean(entries, axis=0).tolist()}
        for w, entries in sorted(by_word.items())
    }
    return out


def candidates(split):
    def read(path):
        with np.load(path) as f:
            return (
                [(str(k), str(w)) for k, w in zip(f["ids"], f["names"], strict=True)],
                f["methods"].tolist(),
                np.unpackbits(f["fields"], axis=-1).astype(bool),
            )

    ids, names, fields = read(SWITCH / (split + ".npz"))
    assert np.all(
        ((fields[:, 2:] == fields[:, [0]]).all((2, 3)))
        | ((fields[:, 2:] == fields[:, [1]]).all((2, 3)))
    )
    n = 2
    panels = {"switch": (names[:n], fields[:, :n])}
    if split != "extent":
        same, names, fields = read(ROOT / (split + ".npz"))
        assert ids == same
        np.testing.assert_array_equal(fields[:, :2], panels["switch"][1])
        panels["speech"] = names, fields
    file = "predictions" if split == "coherence" else "proposals"
    keys, earlier, older = read(Path("run", split, file + ".npz"))
    assert set(keys) == set(ids) and len(set(keys)) == len(keys) == len(ids)
    order = {pair: j for j, pair in enumerate(keys)}
    older = older[[order[p] for p in ids]]
    # Include deliberately poor controls too. Discard masks that repeat an entire column.
    keep = [
        i
        for i in range(len(earlier))
        if not any(
            np.array_equal(older[:, i], bank) for bank in fields.transpose(1, 0, 2, 3)
        )
    ]
    panels["extended"] = (
        names + [split + "/" + earlier[i] for i in keep],
        np.concatenate([fields, older[:, keep]], axis=1),
    )
    return ids, panels


def main():
    from knowledge.grounding import masks

    ids = set()
    for split in PANELS:
        with np.load(SWITCH / (split + ".npz")) as f:
            ids.update(map(int, f["ids"]))
    labels = {(str(k), w): mask for k, w, mask in masks(ids)}
    out = {"columns": COLUMNS, "panels": {}}
    for split in PANELS:
        keys, banks = candidates(split)
        expected = {
            (k, w): (n, scores[0][0])
            for k, w, n, _, scores in orjson.loads(
                (SWITCH / (split + "-matches.json")).read_bytes()
            )
        }
        panels = out["panels"][split] = {}
        for group, (names, bank) in banks.items():
            rows = []
            for key, fields in zip(keys, bank, strict=True):
                if key not in labels:
                    continue
                mask = labels[key]
                stats = limits(mask, fields)
                assert expected[key] == (int(mask.sum()), stats[0])
                rows.append([*key, int(mask.sum()), stats])
            assert len(rows) == len(expected)
            summary = summarize(rows)
            panels[group] = {"methods": names, **summary}
            print(
                split,
                group,
                len(rows),
                np.array(summary["all"]["means"])[:, 0].round(4),
                flush=True,
            )
            (ROOT / f"{split}-{group}-limits.json").write_bytes(
                orjson.dumps(rows) + b"\n"
            )
    (ROOT / "limits.json").write_bytes(
        orjson.dumps(out, option=orjson.OPT_INDENT_2) + b"\n"
    )


if __name__ == "__main__":
    main()
