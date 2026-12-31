"""Recover withheld query depth for the visibility evaluator only."""

from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

from tree.capture import NAMES, render, setup

ROOT = Path("cache/passive")


def capture(name):
    _, _, set_pose, focus, distance = setup(name)
    with np.load(ROOT / f"{name}_eval.npz") as gt:
        masks = gt["query"]
        samples = []
        for action in gt["actions"][10:]:
            set_pose(action)
            for j in range(3):
                _, d, _, links = render(focus, distance, j, True)
                np.testing.assert_array_equal(masks[len(samples)], links)
                samples.append(d)
    np.savez_compressed(ROOT / f"{name}_truth_z.npz", z=samples)


if __name__ == "__main__":
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    for name in NAMES:
        capture(name)
    p.disconnect()
