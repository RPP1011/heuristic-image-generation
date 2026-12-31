"""Forecast a fresh silhouette without any test inputs. Save every probability map."""

import numpy as np

from recurrence.data import ROOT as PRIOR

from .data import ROOT
from .model import normalize, reflect

METHODS = ["shared", "exchanged", "raw", "previous", "decoded", "learned"]


def mean(rows):
    p = 0.81 ** np.arange(len(rows))
    return np.average(rows, axis=0, weights=p)


def decoded(root, phase, words):
    with np.load(root / (phase + ".npz")) as f:
        assert np.array_equal(f["words"], words)
        return np.stack([reflect(normalize(v >= 16)) for v in f["params"][..., 7]])


def run():
    parts = []
    all_words = []
    for phase in ["base", "lessons"]:
        with np.load(ROOT / (phase + "-fields.npz")) as f:
            names = f["words"]
            raw, prob = (f["fields"].astype(float) / 65535).transpose(1, 0, 2, 3)
        prior = decoded(PRIOR, phase, names)
        current = decoded(ROOT, phase, names)
        words = np.unique(names)
        x = np.stack([raw, prior, current, prob], 1)
        values = np.stack([mean(x[names == w]) for w in words])
        if phase == "base":
            common = values[:, -1].mean(0)
        shared = np.broadcast_to(common, values[:, 0].shape)
        wrong = np.roll(values[:, -1], -1, axis=0)
        parts.append(np.concatenate([shared[:, None], wrong[:, None], values], axis=1))
        all_words.extend(words)
    forecasts = np.concatenate(parts)
    assert len(set(all_words)) == 80
    assert np.isfinite(forecasts).all()
    np.savez_compressed(
        ROOT / "predictions.npz",
        words=all_words,
        methods=METHODS,
        forecasts=np.rint(forecasts * 65535).clip(0, 65535).astype("uint16"),
    )
    print(forecasts.shape)


if __name__ == "__main__":
    run()
