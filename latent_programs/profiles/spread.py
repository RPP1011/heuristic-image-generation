"""Post hoc diagnostic of how much words still differ after averaging."""

import json

import numpy as np

from discovery.hidden import interval

from .data import ROOT
from .predict import METHODS


def report():
    with np.load(ROOT / "predictions.npz") as f:
        words = f["words"].tolist()
        x = f["forecasts"].astype(float) / 65535
        assert f["methods"].tolist() == METHODS
    out = {}
    for name, section in [("original", slice(0, 64)), ("lessons", slice(64, None))]:
        values = x[section]
        # Use each predictor's own across-word mean, not a shared reference.
        spread = np.sqrt(np.mean((values - values.mean(0)) ** 2, axis=(2, 3)))
        out[name] = {
            "mean_rms": spread.mean(0).tolist(),
            "by_word": dict(zip(words[section], spread.tolist(), strict=True)),
        }
    diagnostics = {}
    for name in ["scores", "lvis"]:
        data = json.loads((ROOT / (name + ".json")).read_bytes())
        rows = {}
        for w, r in data["all"]["terms"].items():
            profile = x[words.index(w)]
            distance = np.square(profile - profile[:1]).mean((1, 2))
            errors = np.asarray(r["mean"])[:, 0]
            gain = errors[0] - errors
            # E[(c-y)^2-(p-y)^2] = 2 E[(p-c)(y-c)] - E[(p-c)^2].
            rows[w] = np.stack([gain + distance, distance, gain], 1)
        diagnostics[name] = {
            "means": interval(np.stack(list(rows.values()))),
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
    return {
        "methods": METHODS,
        "spread": out,
        "decomposition": diagnostics,
        "columns": ["twice_alignment", "departure_squared", "error_reduction"],
    }


if __name__ == "__main__":
    r = report()
    (ROOT / "spread.json").write_text(json.dumps(r, indent=1) + "\n")
    for k, v in r["spread"].items():
        print(k, np.round(v["mean_rms"], 5))
    for k, v in r["decomposition"].items():
        print(k, np.round(np.array(v["means"])[:, :, 0], 6))
