"""RGB-only motion control using the shared renderer on a fixed pixel grid."""

import numpy as np

from . import view3d as v


def encode(images, budget):
    """Keep the aggregate record budget. No fitted or observed camera input."""
    if (
        images.shape != (8, 128, 128, 3)
        or images.dtype != np.uint8
        or not 8 <= budget <= v.MAX_POINTS
    ):
        raise ValueError("expected eight RGB sources and a valid scene size")
    camera = v.Camera(np.eye(3), np.zeros(3), np.full(2, 80.0), np.full(2, 63.5), 0.0)
    origin = np.array([0.0, 0.0, 1.0])
    radius = 1.0
    rng = np.random.default_rng(142)
    batches = []
    for k, ids in enumerate(np.array_split(np.arange(budget), 8)):
        # Uniform subset of the same odd pixel lattice used by stereo.
        index = rng.choice(4096, len(ids), replace=False)
        y, x = 2 * (index // 64) + 1, 2 * (index % 64) + 1
        xy = np.column_stack([x, y])
        coords = np.rint((camera.rays(xy) - origin) * 128 + 127.5)
        q = np.rint(images[k, y, x] * (31 / 255)).astype(int)
        code = q @ [1024, 32, 1]
        batches.append(
            np.column_stack(
                [coords, code >> 8, code & 255, np.full(len(q), k * 32 + 31)]
            )
        )
    return np.vstack(batches).astype(np.uint8), origin, radius, [camera] * 8
