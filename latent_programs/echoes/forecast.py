"""Issue each query independently on the two earlier disjoint image collections."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from discovery.freeze import digest
from discovery.review import SET

from .data import METHODS, ROOT
from .ring import grid, predict, search

SOURCES = {
    "coco": Path("cache/knowledge/coco39.npz"),
    "open": Path("cache/discovery/open.npz"),
}


def single(job):
    x, p = job
    links, direct = search(x, p, direct=True)
    a, b, c = predict(x, p, links, 31)
    e = predict(x, p, direct, 31)[-1]
    return np.rint(np.stack([a, b, e, c]) * 256).astype("i2"), np.column_stack(
        [links[0][:, 0], links[1][:, 0]]
    )


def run():
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for name, path in SOURCES.items():
            with np.load(path) as f:
                images = f["grids"][..., :3]
                ids = f["ids"].astype(str)
            if name == "coco":
                assert (
                    digest(path) == SET["coco"]
                    and len(ids) == 2931
                    and not set(ids) & set(SET["train"])
                )
            else:
                assert len(ids) == 400 and set(ids) == set(
                    Path("run/discovery/open-ids.txt").read_text().split()
                )
            pos = grid(images.shape[1:])
            rng = np.random.default_rng(68203)
            q = np.stack([pos[rng.choice(len(pos), 12, replace=False)] for _ in ids])
            output = list(pool.map(single, zip(images, q, strict=True), chunksize=16))
            values, links = zip(*output, strict=True)
            np.savez_compressed(
                ROOT / (name + ".npz"),
                ids=ids,
                points=q.astype("u1"),
                methods=METHODS,
                values=np.stack(values),
                first=np.stack(links).astype("u1"),
                source=digest(path),
            )
            print(name, len(ids), flush=True)


if __name__ == "__main__":
    run()
