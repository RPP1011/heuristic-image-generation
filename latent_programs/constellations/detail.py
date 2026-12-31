"""Check phase refinement against the same initialization and the unmodified generator."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import material
from contours.fit import XY, register
from discovery.hidden import interval
from recurrence.data import ROOT as PRIOR
from recurrence.fit import view
from transport.detail import SCALES, study

from .data import ROOT
from .material import mix
from .register import match


def folds(grids, inside):
    # In the chosen orientation a negative local Jacobian means a fold.
    dy, dx = np.gradient(grids, axis=(1, 2))
    det = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    return float((det[:, inside] <= 0).mean())


def term(item):
    cv2.setNumThreads(1)
    word, records = item

    @lru_cache(maxsize=24)
    def read(uid):
        return view((uid, (word, 0.0)))

    out = []
    for source, mask, ids in records:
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
        group = [
            (read(k), flip)
            for k, flip in zip(source["sources"], source["mirror"], strict=True)
        ]
        raw = np.stack([v.rgb[:, :: -1 if flip else 1] for v, flip in group])
        (old, _, _), previous = register(group, return_maps=True)
        (pre, _, _), before, _, _ = match(group, refine=False)
        (images, signed, _), moves, confidence, meta = match(group)
        assert source["facing"] == meta["facing"]
        variants = [
            material(images, signed, ids)[0],
            mix(images, signed, ids, confidence)[0],
        ]
        metrics = np.column_stack(
            [
                study(raw, inner),
                study(old, inner),
                study(pre, inner),
                study(images, inner, variants),
            ]
        )
        warps = [folds(t, inner) for t in [previous, XY + before, XY + moves]]
        out.append(
            {"sites": int(inner.sum()), "metrics": metrics.tolist(), "folds": warps}
        )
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
    f = np.stack(
        [np.mean([r["folds"] for r in v if r], 0) for v in rows.values() if any(v)]
    )
    delta = interval(x[:, :, 6] - x[:, :, 2])
    return {
        "passed": all(row[1] > 0 for row in delta),
        "fold_fields": ["previous", "initialized", "refined"],
        "folds": interval(f),
        "fold_delta": interval(f[:, 2] - f[:, 0]),
        "phase_delta": interval(x[:, :, 6] - x[:, :, 4]),
        "words": len(x),
        "poses": sum(len(v) for v in rows.values()),
        "missing": sum(r is None for v in rows.values() for r in v),
        "scales": SCALES,
        "columns": [
            "raw_cosine",
            "raw_simple",
            "previous_cosine",
            "previous_simple",
            "initialized_cosine",
            "initialized_simple",
            "matched_cosine",
            "matched_simple",
            "previous_material_on_new_alignment",
            "matched_material",
        ],
        "mean": interval(x),
        "cosine_delta": delta,
        "amplitude_delta": interval(x[:, :, 9] - x[:, :, 8]),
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
