"""Apply the frozen, conditional light test on held-out RGB images."""

import json

import cv2
import numpy as np

from discovery.hidden import interval

from .lightdata import ROOT, collect

if __name__ == "__main__":
    cv2.setNumThreads(1)
    fit = json.loads((ROOT / "weights.json").read_text())
    a, b = fit["surface"]
    c = fit["constant"]
    matrix = collect("test")
    residuals = (
        np.array(
            [[0, 0, 0, -4096], [0, 0, c, -4096], [-a, -b, 0, -4096], [a, b, 0, -4096]],
            float,
        )
        / 4096
    )
    mse = np.einsum("ki,nij,kj->nk", residuals, matrix, residuals)
    np.savez_compressed(ROOT / "errors.npz", mse=mse)
    d = {
        "labels": ["zero", "constant", "reverse", "learned"],
        "mse": interval(mse),
        "reduction": interval(mse - mse[:, [-1]]),
    }
    print(d)
    (ROOT / "test.json").write_text(json.dumps(d, indent=1) + "\n")
