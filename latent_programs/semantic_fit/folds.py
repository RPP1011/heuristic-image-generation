"""Fit disjoint folds once. Keep intermediate weights outside the release."""

from concurrent.futures import ProcessPoolExecutor

from .learn import observation, save, train
from .sources import CACHE, ROSTER


def fit(fold):
    train_ids = [
        (label, k)
        for label, row in ROSTER.items()
        for j, k in enumerate(row)
        if j != fold
    ]
    held = {row[fold] for row in ROSTER.values()}
    assert not held.intersection(k for _, k in train_ids)
    save(
        CACHE / f"fold-{fold}",
        *train([observation(label, k) for label, k in train_ids]),
    )
    return fold


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for n in pool.map(fit, range(4)):
            print("trained", n, flush=True)
