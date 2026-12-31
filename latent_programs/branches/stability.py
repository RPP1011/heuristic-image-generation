"""Does the 4×4 codec preserve an edit through a uint8 RGB roundtrip?

Run OPENBLAS_NUM_THREADS=1 python -m branches.stability. Compare the same
central quarter in each condition, using all remaining cells as controls.
All pixel errors are mean absolute channel differences in byte units.
"""

import json
from pathlib import Path

import numpy as np

import codec

CASES = ("none", "color", "detail")
DELTA = np.array([6, -3, 4], np.int16)
BOOST = 2


def _edit(x, case, direction=1):
    """Apply in signed state. Gain-zero cells have no detail to amplify."""
    y = x.astype(np.int16)
    if case == "color":
        y[..., :3] += direction * DELTA
    elif case == "detail":
        y[..., 4] += (direction * BOOST) * (y[..., 4] > 0)
    elif case != "none":
        raise ValueError("unknown intervention")
    return y


def _bound(x):
    return np.clip(x, 0, [31, 31, 31, 255, 15]).astype(np.uint8)


def _decode(x, book):
    return np.rint(codec.render(x, book)).astype(np.uint8)


def _quarter(x):
    h, w = x.shape[1:3]
    return x[:, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]


def _outside(x):
    """Flatten only the area outside the edited quarter for each batch item."""
    mask = np.ones(x.shape[1:3], bool)
    _quarter(mask[None])[:] = False
    return x[:, mask]


def _rate(mask):
    return mask.reshape(len(mask), -1).mean(axis=1)


def _mae(a, b):
    return _rate(np.abs(a.astype(np.int16) - b))


def _effective_match(a, b):
    """At zero gain any atom has exactly the same effect."""
    return (
        (a[..., 4] == b[..., 4])
        & ((a[..., 4] == 0) | (a[..., 3] == b[..., 3]))
        & (a[..., :3] == b[..., :3]).all(axis=-1)
    )


def _stability(target, recovered):
    active = target[..., 4] > 0
    pattern = target[..., 3] == recovered[..., 3]
    return {
        "active_cells": active.sum((1, 2)),
        "inactive_cells": (~active).sum((1, 2)),
        "active_pattern_hits": (active & pattern).sum((1, 2)),
        "inactive_pattern_hits": (~active & pattern).sum((1, 2)),
        "gain_match": _rate(target[..., 4] == recovered[..., 4]),
        "rgb5_match": _rate((target[..., :3] == recovered[..., :3]).all(axis=-1)),
        "exact_match": _rate((target == recovered).all(axis=-1)),
        "effective_match": _rate(_effective_match(target, recovered)),
    }


def _pixel_target(raw, original, edited, case, book):
    """Apply the requested additive effect to RAW pixels, preserving raw residuals."""
    if case == "none":
        return raw
    if case == "color":
        shift = DELTA.astype(np.float32) * (255 / 31)
    else:
        delta = codec.GAIN[edited[..., 4]] - codec.GAIN[original[..., 4]]
        shift = codec.unpack(book[original[..., 3]] * delta[..., None])[..., None]
    return np.rint((raw + shift).clip(0, 255)).astype(np.uint8)


def measure(rgb, book):
    """Return case -> metric -> one value per image, without dataset access."""
    if (
        rgb.ndim != 4
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or any(v % 16 for v in rgb.shape[1:3])
    ):
        raise ValueError(
            "expected a batch of uint8 RGB images with sides divisible by 16"
        )
    grid = codec.encode(rgb, book)
    original = _quarter(grid)
    baseline = _decode(grid, book)
    outside = _outside(baseline)
    report = {}
    for case in CASES:
        state = _edit(original, case)
        edited = grid.copy()
        intended = _quarter(edited)
        intended[:] = _bound(state)
        rendered = baseline if case == "none" else _decode(edited, book)
        recovered = codec.encode(rendered, book)
        reread = _decode(recovered, book)
        read_cells = _quarter(recovered)
        raw_target = _pixel_target(_quarter(rgb), original, intended, case, book)
        direct_outside = _outside(rendered)
        roundtrip_outside = _outside(reread)
        if case == "none":
            control = roundtrip_outside
        stats = _stability(intended, read_cells)
        stats.update(
            clamped_cells=_rate((state != intended).any(axis=-1)),
            direct_target_mae=_mae(_quarter(rendered), raw_target),
            roundtrip_target_mae=_mae(_quarter(reread), raw_target),
            direct_change_mae=_mae(_quarter(rendered), _quarter(baseline)),
            roundtrip_mae=_mae(_quarter(reread), _quarter(rendered)),
            direct_spill=_rate((direct_outside != outside).any(axis=-1)),
            roundtrip_spill=_rate((roundtrip_outside != control).any(axis=-1)),
            outside_drift_mae=_mae(roundtrip_outside, outside),
        )
        for name, source in (
            ("signed", state),
            ("latent", intended),
            ("rgb", read_cells),
        ):
            undo = _bound(_edit(source, case, -1))
            stats[name + "_undo_exact"] = _rate((undo == original).all(axis=-1))
            stats[name + "_undo_effective"] = _rate(_effective_match(undo, original))
            stats[name + "_undo_mae"] = _mae(_decode(undo, book), _quarter(baseline))
        report[case] = stats
    return report


def summarize(stats):
    """Pool counts over the entire split, including images with no active cells."""
    summary = {}
    for name, values in stats.items():
        if name.endswith(("_cells", "_hits")) and name != "clamped_cells":
            summary[name] = int(np.sum(values))
        else:
            summary[name] = float(np.mean(values))
    for group in ("active", "inactive"):
        hits = summary[group + "_pattern_hits"]
        n = summary[group + "_cells"]
        summary[group + "_pattern_match"] = hits / n if n else None
    return summary


def main():
    with np.load("cache/branches/raw.npz") as data:
        ids, rgb = data["ids"], data["rgb"]
    book = np.load("run/book.npy")
    batches = []
    for start in range(0, len(rgb), 24):
        batches.append(measure(rgb[start : start + 24], book))
        if start % 240 == 0:
            print(f"{min(start + 24, len(rgb))}/{len(rgb)} images", flush=True)
    columns = list(batches[0]["none"])
    report = {
        "n": len(ids),
        "region": "center half of both axes (one quarter of all cells)",
        "color_delta": DELTA.tolist(),
        "detail_active_gain_delta": BOOST,
        "definitions": {
            "matches": "Cell agreement after uint8 render, then re-encode, against the intended bounded code. Active means intended gain > 0. Effective ignores pattern differences at zero gain.",
            "clamped_cells": "Fraction of edited-region cells where any requested code exceeded its range.",
            "target_mae": "Versus raw central RGB plus requested shift or bounded gain change times original atom, clipped and rounded to uint8.",
            "direct_change_mae": "Edited central render vs original render.",
            "roundtrip_mae": "Central re-decoded RGB vs direct edited render.",
            "spill": "Fraction of outside pixels changed vs no edit through the same path. Outside drift compares roundtrip to original first render.",
            "undo": "Negate intervention on signed pre-clamp state, bounded latent or codes recovered from RGB. Compare to original central codes and their first render. MAE in 0–255 channel units.",
        },
        "columns": columns,
        "ids": ids.tolist(),
        "summary": {},
        "rows": {},
    }
    for case in CASES:
        stats = {k: np.concatenate([b[case][k] for b in batches]) for k in columns}
        report["summary"][case] = summarize(stats)
        report["rows"][case] = np.column_stack(list(stats.values())).round(6).tolist()
    Path("run/branch_stability.json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
