"""Interventions on the weights behind the existing word responses."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from discovery.review import SET
from provenance.trace import digest
from recurrence.features import DIM, features
from recurrence.moments import Q
from recurrence.response import directions, memory, unpointed, upscale, weights

from .data import CACHE, PANELS, ROOT
from .score import save

METHODS = [
    "generic",
    "exchanged",
    "actual",
    "specific",
    "no_angles",
    "no_contrast",
    "no_light",
    "diagonal",
]
BLOCKS = ["angles", "contrast", "light"]
CHANNELS = np.tile([0] * 6 + [1, 1, 2] + [0] * 4 + [1, 1, 2], 6)


def parameters(w, phase):
    p, common = weights()
    a = memory(phase)[w] / Q
    raw = (a[1:] + 12 * common) / (a[0] + 12)
    diag = (1.5 * raw - 0.75 * common) * np.diag(p)
    base, other, word = directions(w, phase)
    true = 1.5 * word - 0.75 * base
    generic = 0.75 * base
    return np.stack(
        [
            generic,
            1.5 * other - 0.75 * base,
            true,
            true - generic,
            *[true * (CHANNELS != j) for j in range(3)],
            diag,
        ]
    ).astype("f")


def panel(name):
    with np.load(ROOT / (name + ".npz")) as f:
        return [(str(k), str(w)) for k, w in zip(f["ids"], f["words"], strict=True)]


def observe(item):
    cv2.setNumThreads(1)
    name, uid, words = item
    image = cv2.imread(str(Path("cache", name, uid + ".png")))[:, :, ::-1].copy()
    x = features(image)
    out = []
    for w in words:
        phase = "fit" if w in SET["words"] else "lessons"
        raw = x @ parameters(w, phase).T
        # Retain the exact floating-point grouping used in the live model.
        prior = unpointed(x, w, phase)
        np.testing.assert_allclose(raw[..., :3], prior, atol=5e-5)
        raw[..., :3] = prior
        full = upscale(raw, image.shape[:2])
        a = np.stack(
            [
                cv2.resize(v, (32, 32), interpolation=cv2.INTER_AREA)
                for v in full.transpose(2, 0, 1)
            ]
        )
        out.append(np.rint(4096 * a).clip(-32768, 32767).astype("int16"))
    return out


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    names = [*SET["words"], *SET["lessons"]]
    betas = [parameters(w, "fit" if w in SET["words"] else "lessons") for w in names]
    np.savez_compressed(
        ROOT / "filters.npz", words=names, betas=betas, methods=METHODS, blocks=CHANNELS
    )
    assert np.array(betas).shape == (80, len(METHODS), DIM)
    out = {}
    with ProcessPoolExecutor(2) as pool:
        for name in PANELS:
            entries = panel(name)
            groups = {}
            for uid, w in entries:
                groups.setdefault(uid, []).append(w)
            jobs = [(name, uid, ws) for uid, ws in groups.items()]
            assert entries == [(k, w) for _, k, ws in jobs for w in ws]
            target = np.lib.format.open_memmap(
                CACHE / (name + "-filters.npy"),
                mode="w+",
                dtype="int16",
                shape=(len(entries), len(METHODS), 32, 32),
            )
            n = 0
            for rows in pool.map(observe, jobs, chunksize=12):
                target[n : n + len(rows)] = rows
                n += len(rows)
            target.flush()
            assert n == len(entries)
            d = {"events": n, "hash": digest(target)}
            if name == "recurrence":
                with np.load("run/recurrence/proposals.npz") as f:
                    assert entries == list(zip(f["ids"], f["names"], strict=True))
                    diff = abs(target[:, :3].astype(int) - f["heat"])
                    d.update(
                        different=int(np.count_nonzero(diff)),
                        max_difference=int(diff.max()),
                    )
            out[name] = d
            print(name, d, flush=True)
    save("filter-hashes", out)


if __name__ == "__main__":
    run()
