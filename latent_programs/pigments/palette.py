"""Look up an empirical color distribution, omitting every mention of a named subject."""

import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .data import ROOT, WORDS
from .observe import BINS, NOUNS


def swatches(hist, terms):
    # The reference distribution is balanced over words despite large differences in frequency.
    pos, shift = hist.astype("f").transpose(1, 0, 2)

    def density(rows):
        v = np.stack([rows[terms == i].sum(0) for i in range(len(WORDS))])
        smooth = gaussian_filter(
            v.reshape(len(v), BINS, BINS, BINS), (0, 0.92, 0.73, 0.73)
        ).reshape(v.shape)
        return smooth / np.maximum(smooth.sum(1, keepdims=True), 1e-9)

    good = density(pos)
    elsewhere = density(shift)
    common = (good.sum(0) - good) / (np.count_nonzero(good.sum(1)) - 1)
    bg = 0.52 * elsewhere + 0.48 * common
    vote = np.log((good + 0.00012) / (bg + 0.00012)).clip(-3, 3)
    mass = good * np.maximum(0, vote) ** 3
    coords = (np.indices((BINS,) * 3).reshape(3, -1).T * 16).clip(0, 255)
    lab = (mass @ coords) / np.maximum(mass.sum(1, keepdims=True), 1e-12)
    rgb = cv2.cvtColor(np.rint(lab).astype("uint8")[None], cv2.COLOR_LAB2RGB)[0]
    return rgb, np.rint(vote * 4096).astype("i2")


def pool():
    with np.load(ROOT / "fit.npz") as f:
        terms, hist, nouns = f["terms"], f["hist"], f["noun_present"]
        assert f["nouns"].tolist() == NOUNS and f["words"].tolist() == WORDS
    rgb, vote = swatches(hist, terms)
    np.savez_compressed(ROOT / "lookup.npz", words=WORDS, vote=vote, rgb=rgb)
    print(list(zip(WORDS, rgb.tolist(), strict=True)), flush=True)
    book = {}
    for j, noun in enumerate(NOUNS):
        use = ~nouns[:, j]
        rgb, _ = swatches(hist[use], terms[use])
        book[noun] = {
            w: {
                "rgb": color if np.any(use & (terms == i)) else None,
                "count": int((use & (terms == i)).sum()),
            }
            for i, (w, color) in enumerate(zip(WORDS, rgb.tolist(), strict=True))
        }
    (ROOT / "swatches.json").write_text(json.dumps(book, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    pool()
