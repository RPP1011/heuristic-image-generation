"""How much fine detail is shared across the three observations of a pose?"""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import material
from contours.fit import register
from discovery.hidden import interval
from recurrence.data import ROOT as PRIOR
from recurrence.fit import view

from .data import ROOT
from .register import match, mix

SCALES = [1, 3, 9]


def residuals(images, interior, sigma):
    return np.stack(
        [(g - cv2.GaussianBlur(g, (0, 0), sigma))[interior] for g in images]
    ).astype(float)


def study(images, interior, variants=()):
    gray = [
        cv2.cvtColor(v.astype("f"), cv2.COLOR_RGB2GRAY) for v in [*images, *variants]
    ]
    rows = []
    for sigma in SCALES:
        res = residuals(gray, interior, sigma)
        x = res[:3]
        gram = x @ x.T
        norm = np.sqrt(np.maximum(1e-9, np.diag(gram)))
        scale = np.sqrt(max(1e-9, (x**2).mean()))
        cosine = (gram / np.outer(norm, norm))[np.triu_indices(3, k=1)].mean()
        simple = np.sqrt(np.mean(x.mean(0) ** 2)) / scale
        rows.append(
            [cosine, simple, *[np.sqrt(np.mean(t * t)) / scale for t in res[3:]]]
        )
    return np.asarray(rows)


def term(item):
    cv2.setNumThreads(1)
    word, records = item

    @lru_cache(maxsize=20)
    def read(uid):
        return view((uid, (word, 0.0)))

    out = []
    for source, mask, ids in records:
        raw = np.stack(
            [
                read(k).rgb[:, :: -1 if flip else 1]
                for k, flip in zip(source["sources"], source["mirror"], strict=True)
            ]
        )
        group = [
            (read(k), flip)
            for k, flip in zip(source["sources"], source["mirror"], strict=True)
        ]
        inner = (
            cv2.erode(
                mask.repeat(4, 0).repeat(4, 1).astype("uint8"),
                np.ones((9, 9), "uint8"),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        )
        if not inner.any():
            out.append(None)
            continue
        previous = register(group)[0]
        (images, signed, _), _, confidence = match(group)
        variants = [
            material(images, signed, ids)[0],
            mix(images, signed, ids, confidence)[0],
        ]
        row = np.column_stack(
            [study(raw, inner), study(previous, inner), study(images, inner, variants)]
        )
        out.append({"sites": int(inner.sum()), "metrics": row.tolist()})
    return word, out


def inputs():
    for phase in ["base", "lessons"]:
        source = json.loads((ROOT / (phase + "-sources.json")).read_bytes())
        with (
            np.load(ROOT / (phase + ".npz")) as new,
            np.load(PRIOR / (phase + ".npz")) as old,
        ):
            assert np.array_equal(old["words"], new["words"])
            interior = (new["params"][..., 7] >= 16) & (old["params"][..., 7] >= 16)
            ids = new["bindings"]
            names = new["words"]
        for word, rows in source.items():
            idx = names == word
            yield word, list(zip(rows, interior[idx], ids[idx], strict=True))


def report(rows):
    complete = [
        np.mean([r["metrics"] for r in v if r], axis=0) for v in rows.values() if any(v)
    ]
    x = np.stack(complete)
    return {
        "words": len(x),
        "poses": sum(len(v) for v in rows.values()),
        "missing": sum(r is None for v in rows.values() for r in v),
        "scales": SCALES,
        "columns": [
            "raw_cosine",
            "raw_simple",
            "previous_cosine",
            "previous_simple",
            "matched_cosine",
            "matched_simple",
            "previous_material_on_new_alignment",
            "matched_material",
        ],
        "mean": interval(x),
        "cosine_delta": interval(x[:, :, 4] - x[:, :, 2]),
        "amplitude_delta": interval(x[:, :, 7] - x[:, :, 6]),
    }


def run():
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = dict(pool.map(term, inputs()))
    out = report(rows)
    print(out["words"], out["poses"], out["missing"])
    print(np.array(out["mean"])[:, :, 0].round(4))
    print(np.array(out["cosine_delta"]).round(4))
    print(np.array(out["amplitude_delta"]).round(4))
    (ROOT / "detail.json").write_text(json.dumps(out | {"rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    run()
