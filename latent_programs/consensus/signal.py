"""Aggregate within a word before comparing image parameters across words."""

import json

import numpy as np

from discovery.hidden import interval
from discovery.review import SET
from recurrence.moments import Q
from recurrence.response import memory

from .data import MODELS, ROOT
from .score import save


def summarize(data, ownership):
    out = {
        "summary_fields": [
            "motif_changed",
            "all_gains_zero",
            "mean_abs_gain",
            "dispersion",
            "partial_opacity",
            "unquantized_rgb_dispersion",
        ],
        "errors": ["mae", "gradient_cosine"],
        "stages": ["tiles", "readout", "without_votes", "without_detail", "flat_rgb"],
        "interior": [
            "pair_cosine",
            "mean_rms",
            "fusion_rms",
            "tiles_rms",
            "readout_rms",
            "without_votes_rms",
            "without_detail_rms",
            "flat_rgb_rms",
        ],
        "source_fields": ["target", "other", "neither", "unknown"],
        "scales": [1, 3, 9],
    }
    for phase, words in [
        ("fit", SET["words"]),
        ("lessons", SET["lessons"]),
        ("all", list(data)),
    ]:
        d = out[phase] = {}
        if phase != "all":
            d["shrinkage"] = {
                w: 12 / (12 + float(memory(phase)[w][0]) / Q) for w in words
            }
        for name in MODELS:
            rows = [data[w][name] for w in words]
            table = d[name] = {"words": len(words), "poses": sum(map(len, rows))}
            for key in ["summary", "shares", "errors", "source_errors", "interior"]:
                groups = [[r[key] for r in v if r[key] is not None] for v in rows]
                x = np.stack([np.mean(v, 0) for v in groups if v])
                table[key] = interval(x)
                if key == "interior":
                    table["interior_terms"] = len(x)
                    table["interior_poses"] = sum(map(len, groups))
                if key == "errors":
                    table["without_votes_minus_readout"] = interval(x[:, 2] - x[:, 1])
            for key in ["motifs", "indices_without_votes"]:
                counts = np.sum([v[key] for g in rows for v in g], 0)
                p = counts / counts.sum()
                table[key] = {
                    "counts": counts.tolist(),
                    "effective_number": float(
                        np.exp(-np.sum(p[p > 0] * np.log(p[p > 0])))
                    ),
                }
            if phase == "fit":
                t = np.stack(
                    [
                        np.mean([r["values"] for r in ownership[w][name]], 0)
                        for w in words
                    ]
                )
                table["first_source"] = interval(t[:, 4:8])
                table["mean_other_two"] = interval((3 * t[:, :4] - t[:, 4:8]) / 2)
                table["first_minus_others"] = interval(1.5 * (t[:, 4:8] - t[:, :4]))
    return out


if __name__ == "__main__":
    data = json.loads((ROOT / "weight-rows.json").read_bytes())
    source = json.loads((ROOT / "evaluation.json").read_bytes())
    result = summarize(data, source)
    save("signals", result)
    for name in MODELS:
        d = result["all"][name]
        for key in ["summary", "shares", "errors", "interior", "source_errors"]:
            print(name, key, np.round(np.array(d[key])[..., 0], 4))
        print(
            "origin", np.round(np.array(result["fit"][name]["first_minus_others"]), 4)
        )
