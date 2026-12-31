"""Assemble an offline RGB5 region inspector from the frozen codec and seam model."""

import base64
import json
from pathlib import Path

import numpy as np

from branches.affinity import PATH
from codec import GAIN

DEMO = Path("cache/planning/control/search/giraffe_0.png")
OUT = Path("cache/branches/tokens.html")


def build():
    with np.load(PATH) as params:
        costs = -np.log1p(-params["color"])
    config = {
        "book": np.load("run/book.npy").tolist(),
        "gains": GAIN.tolist(),
        "costs": costs.tolist(),
        "demo": "data:image/png;base64," + base64.b64encode(DEMO.read_bytes()).decode(),
    }
    file = Path(__file__)
    html = file.with_suffix(".html").read_text()
    html = html.replace("/*TREE*/", file.with_name("token_tree.js").read_text())
    html = html.replace(
        "/*CONFIG*/null", json.dumps(config, separators=(",", ":"), allow_nan=False)
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    return OUT


if __name__ == "__main__":
    print(build())
