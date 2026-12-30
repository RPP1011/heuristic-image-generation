"""Search a finite library of short descriptions for each 4x4 pattern."""

import json
from pathlib import Path

import numpy as np

from codec import normalize


def library():
    y, x = np.mgrid[-1.5:2, -1.5:2]
    for angle in range(0, 180, 10):
        a = np.deg2rad(angle)
        u = (np.cos(a) * x + np.sin(a) * y).ravel()
        yield ("ramp", angle, 0, 0), u
        for offset in [-1, -0.5, 0, 0.5, 1]:
            for k in [1, 3, 8]:
                yield ("edge", angle, offset, k), np.tanh(k * (u - offset))
                yield ("ridge", angle, offset, k), np.exp(-k * (u - offset) ** 2)
        for phase in [0, 45, 90, 135]:
            for f in [1, 1.5, 2, 2.5]:
                yield (
                    ("wave", angle, phase, f),
                    np.cos(np.pi * f * u / 4 + np.deg2rad(phase)),
                )


def fit(book):
    params, atoms = zip(*library(), strict=False)
    x = normalize(np.array(atoms)).astype(float)
    y = book.astype(float)

    def search(cols):
        a = x[:, cols]
        b = y[:, cols]
        ca, cb = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        cov = cb @ ca.T
        var = np.maximum((ca * ca).sum(1), 1e-8)
        choice = (cov**2 / var).argmax(1)
        scale = cov[np.arange(len(y)), choice] / var[choice]
        bias = b.mean(1) - scale * a[choice].mean(1)
        return choice, scale, bias, bias[:, None] + scale[:, None] * x[choice]

    choice, scale, bias, pred = search(np.arange(16))
    loo = np.column_stack([search(np.arange(16) != i)[3][:, i] for i in range(16)])

    def score(p):
        return 1 - ((p - y) ** 2).sum(1) / (y * y).sum(1)

    return [
        {
            "form": params[j],
            "gain": float(scale[i]),
            "offset": float(bias[i]),
            "fit": float(score(pred)[i]),
            "omitted": float(score(loo)[i]),
        }
        for i, j in enumerate(choice)
    ]


if __name__ == "__main__":
    result = fit(np.load("run/book.npy"))
    Path("run/rules.json").write_text(json.dumps(result, indent=2) + "\n")
    for k in ("fit", "omitted"):
        a = np.array([d[k] for d in result])
        print(
            k, np.percentile(a, [0, 25, 50, 75, 100]), (a >= 0.8).sum(), (a < 0).sum()
        )
