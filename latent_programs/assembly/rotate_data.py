"""Three disjoint subsets per held-out subject, with two observable depth shells."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .observe import N, depth_shell


@dataclass(frozen=True)
class Trial:
    row: int
    a: np.ndarray
    b: np.ndarray
    source_ids: np.ndarray
    reference_ids: np.ndarray
    rotation: np.ndarray


def shell(xyz):
    return (np.argwhere(depth_shell(xyz)) + 0.5) * (2 / N) - 1


def split(row, xyz):
    if xyz.shape != (2048, 3):
        raise ValueError("expected a 2048-point surface")
    rng = np.random.default_rng(9331 + row)
    source, target, reference = np.split(rng.permutation(2048), [640, 1280])
    pose = Rotation.random(random_state=rng).as_matrix()
    return Trial(
        row, shell(xyz[source]), shell(xyz[target] @ pose), source, reference, pose
    )


def trials(confirm):
    from .bench import cohort

    if confirm:
        import json
        from pathlib import Path

        root = Path("run")
        seen = set(
            json.loads((root / "assembly_contact_scores.json").read_text())["test_ids"]
        )
        for name in ("test", "replication"):
            seen.update(
                x["id"]
                for x in json.loads((root / f"assembly_{name}.json").read_text())[
                    "cases"
                ]
            )
        cases = cohort("test", 512)[384:]
        assert (
            len(cases) == 128
            and len(seen) == 384
            and not seen.intersection(i for i, _ in cases)
        )
    else:
        cases = cohort("val", 24)
    return [split(i, p) for i, p in cases]
