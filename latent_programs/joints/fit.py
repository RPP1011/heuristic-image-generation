"""Bounded CPU batch. Each worker sees only depth and camera matrices."""

from concurrent.futures import ProcessPoolExecutor

import cv2

from .data import DEV, FRESH, stage
from .infer import save


def fit(task):
    cv2.setNumThreads(1)
    save(*task)


if __name__ == "__main__":
    names = DEV + FRESH
    stage(names)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(fit, [(name, n) for n in (12, 8, 4, 2) for name in names]))
