"""Pack the matched initial IDs, rules and optional held-out patches into an offline viewer."""

import base64
import json
from pathlib import Path

import numpy as np

from predict import ARMS, RUN, SEEDS, library
from summarize_predict import shapes


def pack(x):
    return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()


def build(examples=None):
    seed = SEEDS[0]
    rules = np.load(RUN / f"predict_{seed}.npz")
    usage = np.load(RUN / f"predict_use_{seed}.npz")
    payload = {
        "scores": json.loads((RUN / "predict.json").read_text())["scores"],
        "models": [],
    }
    for arm in ARMS:
        levels = library(arm, seed)
        payload["models"].append(
            [
                {
                    "data": pack(b.astype("<f4")),
                    "children": rules[f"{arm}_{j}"][:, :, 0].tolist(),
                    "usage": usage[f"{arm}_{j}"][0].tolist(),
                    "plane": shapes(b)[0].tolist(),
                }
                for j, b in enumerate(levels)
                if j
            ]
        )
    if examples:
        z = np.load(examples)
        payload["patches"] = {s: pack(z[s].astype("<f4")) for s in ["8", "16", "32"]}
        payload["ids"] = z["ids"].tolist()
    root = RUN.parent
    html = (root / "prediction_view.html").read_text()
    (root / "prediction.html").write_text(
        html.replace("/*DATA*/null", json.dumps(payload, separators=(",", ":")))
    )


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
