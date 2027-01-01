"""Apply the fixed attachment methods to older, separately authored animal scenes."""

import json

import numpy as np

from .attachment import observations
from .features import predict
from .sources import RUN


def score():
    weights = np.load(RUN / "model" / "attachment.npz", allow_pickle=False)["forest"]
    rows = []
    for folder, key in [("tabby", "cat"), ("stripes", "zebra")]:
        scene = json.loads((RUN.parent / folder / "scene.json").read_bytes())
        for r in observations(scene, key, folder):
            scores = predict(weights, r.pop("x"))[:, 1]
            r["learned"] = r["choices"][int(scores.argmax())]
            r["hybrid"] = r["enclosing"] if r["has_container"] else r["learned"]
            rows.append(r)
    for key in ("cat", "zebra"):
        cases = [r for r in rows if r["name"] == key]
        print(
            key,
            len(cases),
            {
                k: sum(r[k] == r["target"] for r in cases)
                for k in ("nearest", "enclosing", "learned", "hybrid")
            },
        )
        print(
            "Missed",
            [
                (r["child"], r["target"], r["hybrid"])
                for r in cases
                if r["target"] != r["hybrid"]
            ],
        )
    (RUN / "transfer.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    score()
