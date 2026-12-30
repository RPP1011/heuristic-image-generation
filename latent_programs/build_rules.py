"""Export an offline rule laboratory. Validation outcomes are used only for display."""

import json
from pathlib import Path

import numpy as np

from rule_program import SCALES, Generator, partitions

ROOT = Path(__file__).resolve().parent


def build():
    root = ROOT / "run"
    h = partitions()[2]
    report = json.loads((root / "generator.json").read_text())
    g = Generator()
    with np.load(root / "generator_validation.npz") as val:
        payload = {
            "trees": [r["tree"] for r in report["history"]],
            "outcomes": val["counts"][:, h].tolist(),
            "keys": h.tolist(),
            "patterns": np.load(root / "book.npy")[g.centers].round(6).tolist(),
            "leaves": [
                {s: v.round(10).tolist() for s, v in Generator(r).leaves.items()}
                for r in SCALES
            ],
        }
    html = (ROOT / "rule_view.html").read_text()
    (ROOT / "rule_explorer.html").write_text(
        html.replace("/*DATA*/null", json.dumps(payload, separators=(",", ":")))
    )


if __name__ == "__main__":
    build()
