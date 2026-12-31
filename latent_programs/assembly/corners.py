"""Trace of the largest silhouette loss when quiet slots are reset."""

import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from .budget import DEST, Budget
from .fetch import ROOT
from .program import WEIGHTS, Vocabulary, pack, points, unpack
from .render import score, view
from .weight_board import MUTED, PAPER, text


def usage(model, slot, option):
    # Post-hoc scoring only, no effect on the program or its generation.
    categories = Counter()
    dominant = Counter()
    rows = np.flatnonzero(model.index[:, slot] == option)
    with h5py.File(ROOT / "train0.h5") as f:
        for rid in rows:
            categories[int(f["label"][rid, 0])] += 1
            xyz, ids = points(model.decode(model.index[rid]))
            mask = model.groups[ids] == slot
            if mask.any():
                near = cKDTree(f["data"][rid]).query(xyz[mask])[1]
                dominant[int(np.bincount(f["seg"][rid][near]).argmax())] += 1
            else:
                dominant["empty"] += 1
    return {
        "rows": rows.tolist(),
        "categories": dict(categories),
        "dominant_segment": dict(dominant),
    }


def main():
    report = json.loads(DEST.read_text())
    row = max(
        report["cases"],
        key=lambda r: r["scores"]["full"]["iou"] - r["scores"]["quiet"]["iou"],
    )
    i = row["id"]
    with h5py.File(ROOT / "test0.h5") as f:
        ref = f["data"][i]
        labels = f["seg"][i]
        category = int(f["label"][i, 0])
    q = unpack(bytes.fromhex(row["codes"]["full"]))
    with np.load(WEIGHTS) as w:
        m = Vocabulary(w, "learned")
    plan = Budget(m)
    default = plan.reset(q, plan.quiet)
    changed = np.flatnonzero(default != q)
    xyz, ids = points(m.decode(q))
    groups = m.groups[ids]
    semantic = labels[cKDTree(ref).query(xyz)[1]]
    base = score(ref, xyz)["iou"]
    assert abs(base - row["scores"]["full"]["iou"]) < 1e-8
    outputs = []
    board = Image.new("RGB", (1160, 238 + len(changed) * 178 + 70), PAPER)
    pen = ImageDraw.Draw(board)
    text(pen, 27, 23, "Four separate choices support one table", 32, True)
    text(
        pen,
        27,
        83,
        f"Object {i} had the largest loss among 128 shapes after resetting eight low-use slots.",
        19,
    )
    text(
        pen,
        27,
        115,
        "Only four differed from their defaults. Each row changes one of them while holding the other 31 fixed.",
        18,
        False,
        MUTED,
    )
    for x, title in [
        (26, "Learned choice"),
        (321, "Original · selected points"),
        (696, "Reset this choice"),
        (1017, "Overlap"),
    ]:
        text(pen, x, 185, title, 17, True)
    for j, slot in enumerate(changed):
        mask = groups == slot
        remove = q.copy()
        remove[slot] = default[slot]
        new_field = m.decode(remove)
        after = points(new_field)[0]
        overlap = score(ref, after)["iou"]
        hits = m.index[:, slot] == q[slot]
        unique, counts = np.unique(semantic[mask], return_counts=True)
        hist = {str(int(k)): int(v) for k, v in zip(unique, counts, strict=True)}
        outputs.append(
            {
                "slot": int(slot),
                "option": int(q[slot]),
                "default": int(default[slot]),
                "support": int(hits.sum()),
                "usage": usage(m, slot, q[slot]),
                "count": int(mask.sum()),
                "center": xyz[mask].mean(0).tolist(),
                "labels": hist,
                "after_hex": pack(remove).hex(),
                "iou": overlap,
            }
        )
        y = 226 + 178 * j
        text(pen, 28, y + 23, f"Slot {slot}   ·   option {q[slot]}", 19, True)
        text(pen, 28, y + 62, f"{hits.sum()} of 2,048 training codes", 16, False, MUTED)
        text(pen, 28, y + 96, f"{mask.sum()} points  →  reset to {default[slot]}", 16)
        text(pen, 1060, y + 49, f"{overlap:.3f}", 22, True, anchor="mt")
        text(pen, 1060, y + 86, f"{overlap - base:+.3f}", 17, False, MUTED, "mt")
        for k, (cloud, tint) in enumerate(((xyz, mask), (after, None))):
            for camera in (0, 1):
                tile = (
                    Image.fromarray(view(cloud, camera, tint)[0])
                    .crop((23, 26, 105, 102))
                    .resize((162, 150))
                )
                board.paste(tile, (281 + 356 * k + 166 * camera, y))
    text(
        pen,
        28,
        y + 191,
        f"Full code {base:.3f}    /    All four reset {row['scores']['quiet']['iou']:.3f}    /    Overlap averages three cameras. Two are shown.",
        18,
        True,
    )
    board.save(ROOT / "corners.png")
    out = {
        "id": i,
        "category": category,
        "full": pack(q).hex(),
        "defaults": pack(default).hex(),
        "iou": base,
        "joint_iou": row["scores"]["quiet"]["iou"],
        "individual": outputs,
    }
    Path("run/assembly_corners.json").write_text(
        json.dumps(out, allow_nan=False, indent=1) + "\n"
    )
    print(out)


if __name__ == "__main__":
    main()
