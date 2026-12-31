"""Commit the decoded predictions before accessing interpolation targets."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from affinity.edits import png
from affinity.fit import material
from contours.fit import View, register
from discovery.geometry import body, component, decode, scene
from quality.fit import encode

from .data import ROOT
from .fusion import fuse, registered

NAMES = ["nearest", "mean", "dense", "bounded"]
DRAWS = [(1, 0, 3, 2), (3, 4, 1, 2), (6, 5, 8, 7), (8, 9, 6, 7)]


def video_sources():
    clips = json.loads(Path("run/affinity/split.json").read_bytes())["clips"]["test"]
    assert len(clips) == 32 and all(len(v) == 10 for v in clips.values())
    return clips


def read(path):
    x = np.load(path)
    assert x.dtype == np.uint8 and x.shape == (128, 128, 3)
    return cv2.resize(x, (192, 192), interpolation=cv2.INTER_CUBIC)


def draw(image):
    state = encode(image, np.ones((192, 192), "f"), np.zeros((192, 192), "f"))
    g = body(
        96,
        96,
        [
            component(p[0], 4 * x - 94, 4 * y - 94, 4, 4, 0, p[1:4], p[4:7])
            for y, row in enumerate(state)
            for x, p in enumerate(row)
        ],
    )
    return decode(scene([g], 192))


def samples(files):
    return [
        (
            View(
                p,
                0,
                None,
                read(p),
                np.full((192, 192), 12, "f"),
                np.zeros((1, 1, 3), "f"),
            ),
            False,
        )
        for p in files
    ]


def forecast(files):
    cv2.setNumThreads(1)
    g = samples(files)
    a = np.stack([v.rgb for v, _ in g])
    rgb, signed, _ = register(g)
    old, _ = material(rgb, signed, np.ones((48, 48), int))
    new, _ = fuse(registered(g)[0])
    return [png(draw(x.astype("f"))) for x in [a[0], a.mean(0), old, new]]


def trials():
    for uid, paths in video_sources().items():
        for j, (a, b, c, t) in enumerate(DRAWS):
            assert not {a, b, c}.intersection({2, 7})
            yield f"{uid}-{j}", [paths[i] for i in (a, b, c)], paths[t]


def run():
    jobs = list(trials())
    with ZipFile(ROOT / "video.zip", "w") as arc, ProcessPoolExecutor(2) as pool:
        for (key, paths, _), row in zip(
            jobs, pool.map(forecast, [r[1] for r in jobs]), strict=True
        ):
            for k, blob in zip(NAMES, row, strict=True):
                arc.writestr(ZipInfo(f"{key}-{k}.png"), blob)
    (ROOT / "video-inputs.json").write_text(json.dumps(jobs, indent=1) + "\n")


if __name__ == "__main__":
    run()
