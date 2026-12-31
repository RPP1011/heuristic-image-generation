"""Ablate whole layers and scramble material. Measure a frozen readout across all images."""

from contextlib import ExitStack
from zipfile import ZipFile

import cv2
import numpy as np

from claims.data import PANELS
from discovery.geometry import decode
from discovery.review import SET, tasks

from . import means, vote
from .data import CACHE, ROOT
from .features import WORDS, describe
from .render import MODELS, NAMES

LAYERS = ["full", "setting", "subjects", "permuted"]
KEYS = ("type", "rgb", "gain")


def reference():
    parts = [vote.load(p) for p in PANELS]
    reference = {
        k: np.concatenate([p[k] for p in parts]) for k in ["ids", "words", *vote.BLOCKS]
    }
    assert len(reference["words"]) == 7261
    assert not set(reference["ids"]) & (
        set(SET["train"]) | set(vote.load("sources")["ids"])
    )
    assert set(reference["words"]) == set(WORDS)
    ix = np.array([WORDS.index(w) for w in reference["words"]])
    data = means.summarize(reference)
    np.savez_compressed(
        ROOT / "readout.npz",
        **data,
        counts=np.bincount(ix),
        ids=reference["ids"],
        labels=reference["words"],
    )
    return data


def variants(z, number):
    setting, *subjects = z["groups"]
    blank = {**z, "groups": subjects, "background": [16] * 3}
    changed = []
    for j, group in enumerate(subjects):
        parts = group["parts"]
        order = np.random.default_rng([734721, number, j]).permutation(len(parts))
        new = [
            {**p, **{k: parts[i][k] for k in KEYS}}
            for p, i in zip(parts, order, strict=True)
        ]
        changed.append({**group, "parts": new})
    return {**z, "groups": [setting]}, blank, {**blank, "groups": changed}


def center(g):
    point = np.array([g["x"], g["y"]]) // 8
    assert np.all((point >= 0) & (point <= 31))
    return point


def pictures(arc, key, z, setting):
    pixels = cv2.imdecode(
        np.frombuffer(arc.read(key + ".png"), np.uint8), cv2.IMREAD_COLOR
    )[:, :, ::-1].copy()
    if int(key[1:]) < 6:
        np.testing.assert_array_equal(pixels, decode(z))
    bg, subjects, changed = variants(z, int(key[1:]))
    if not setting:
        setting.extend([bg, decode(bg)])
    else:
        assert setting[0] == bg
    return [pixels, setting[1], decode(subjects), decode(changed)]


def run():
    cv2.setNumThreads(1)
    data = reference()
    keys, centers, values, roles = [], [], [], []
    folder = CACHE / "layers"
    folder.mkdir(exist_ok=True)
    with ExitStack() as stack:
        archives = [stack.enter_context(ZipFile(m.ROOT / "images.zip")) for m in MODELS]
        for i, (key, (_, terms, seed)) in enumerate(tasks().items()):
            setting = []
            points = []
            items = []
            for j, (arc, m) in enumerate(zip(archives, MODELS, strict=True)):
                z = m.plan(" ".join(terms), seed)
                images = pictures(arc, key, z, setting)
                pos = np.stack([center(g) for g in z["groups"][1:]])
                points.append(pos)
                if i < 6:
                    assert cv2.imwrite(
                        str(folder / f"{key}-{j}.png"), np.hstack(images)[:, :, ::-1]
                    )
                for image in images:
                    for p in pos:
                        items.append(describe(image, (p + 0.5) / 32))
            rgb = {
                b: np.stack(x)
                for b, x in zip(vote.BLOCKS, zip(*items, strict=True), strict=True)
            }
            scores = means.score(data, rgb).reshape(
                len(MODELS), len(LAYERS), len(pos), len(WORDS)
            )
            for j in range(len(pos)):
                keys.append(key)
                roles.append(j)
                centers.append(np.array(points)[:, j])
                values.append(scores[:, :, j])
            if (i + 1) % 40 == 0:
                print(i + 1, flush=True)
    np.savez_compressed(
        ROOT / "decoded.npz",
        keys=keys,
        roles=roles,
        centers=centers,
        values=values,
        classes=WORDS,
        layers=LAYERS,
        methods=NAMES,
    )


if __name__ == "__main__":
    run()
