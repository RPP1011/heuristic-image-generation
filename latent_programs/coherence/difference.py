"""Post hoc inspection of texture agreement by source composition. Never used for generation."""

import json
from collections import defaultdict

import numpy as np

from discovery.hidden import interval

from .data import ROOT
from .fit import METHODS


def grouped(records, maps):
    out = {}
    bins = ["0-25", "25-50", "50-75", "75-100", "incomplete"]
    for method in METHODS:
        groups = {key: defaultdict(list) for key in bins}
        for w, data in records.items():
            for t, r in zip(maps[w][method], data[method], strict=True):
                a = r["values"]
                bucket = min(3, int(4 * a[8])) if a[-2] else 4
                groups[bins[bucket]][w].append(
                    [a[8], a[16], *np.array(t["detail"])[1, :, 0]]
                )
        out[method] = {}
        for k, words in groups.items():
            all_rows = np.concatenate(list(words.values()))
            per_word = np.stack([np.mean(rows, 0) for rows in words.values()])
            out[method][k] = {
                "terms": len(words),
                "poses": len(all_rows),
                "per_pose": all_rows.mean(0).tolist(),
                "per_word": interval(per_word),
            }
    return {
        "fields": ["material_target", "majority", "fine", "medium", "coarse"],
        "groups": out,
    }


if __name__ == "__main__":

    def load(name):
        return json.loads((ROOT / (name + ".json")).read_bytes())

    (ROOT / "difference.json").write_text(
        json.dumps(grouped(load("evaluation"), load("maps")), indent=1) + "\n"
    )
