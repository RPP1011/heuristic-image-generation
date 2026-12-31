"""Pick a fixed random sample of held-out examples before viewing outcomes."""

import numpy as np

from codec import heldout
from scenery.extract import ROOT


def select(ids, groups):
    rng = np.random.default_rng(17291)
    return np.concatenate(
        [
            rng.choice(np.flatnonzero(heldout(ids) & (groups == i)), 8, replace=False)
            for i in range(24)
        ]
    )


if __name__ == "__main__":
    parts = np.load(ROOT / "assignments.npz")
    indices = select(parts["ids"], parts["spatial"])
    samples = np.load(ROOT / "samples.npz")
    np.savez_compressed(
        ROOT / "examples.npz",
        ids=parts["ids"][indices],
        grid=samples["grids"][indices],
        groups=parts["spatial"][indices],
        motifs=parts["motifs"][indices],
    )
