"""The decoding boundary. One grid, one learned codebook, one expansion."""

from functools import lru_cache

import numpy as np

from codec import render


@lru_cache(1)
def book():
    return np.load("run/book.npy")


def decode(z):
    if type(z) is not dict or set(z) != {"tokens"}:
        raise ValueError("The only decoder input is the token grid")
    a = np.asarray(z["tokens"])
    if (
        a.shape != (64, 64, 5)
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or (a > np.array([31, 31, 31, 255, 15])).any()
    ):
        raise ValueError("Expected 64 by 64 integer RGB5, pattern index, gain index")
    return render(a.astype(np.uint8)[None], book())[0].round().astype("u1")
