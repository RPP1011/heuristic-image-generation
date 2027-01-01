"""Positive and negative controls with known placement on five postcard subjects."""

import json
import subprocess
from pathlib import Path

import numpy as np

from .primitive import DEST
from .transfer import held_tiles


def measure():
    inputs = subprocess.check_output(
        ["node", Path(__file__).with_name("observations.mjs")], text=True
    )
    rows = []
    for line in inputs.splitlines():
        record = json.loads(line)
        values = np.asarray(record.pop("samples"))
        for column, label in [(2, "striped"), (3, "plain")]:
            scores, params = held_tiles(values[:, :2], values[:, column], 1)
            record[label] = scores
            if label == "striped":
                record["estimate"] = params
                truth = record["truth"]
                record["pitch_error_fraction"] = abs(
                    params["pitch"] / truth["pitch"] - 1
                )
                record["axis_error_deg"] = abs(
                    (params["angle"] - truth["angle"] + 90) % 180 - 90
                )
        rows.append(record)
    return rows


if __name__ == "__main__":
    result = measure()
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / "postcards.json").write_text(json.dumps(result, indent=2) + "\n")
    for label in ("striped", "plain"):
        gains = np.array(
            [r[label]["local"] - r[label]["local_stripes"] for r in result]
        )
        print(label, len(result), int(sum(gains > 0)), gains.mean(), np.median(gains))
    for key in ("pitch_error_fraction", "axis_error_deg"):
        print(key, np.median([r[key] for r in result]), max(r[key] for r in result))
