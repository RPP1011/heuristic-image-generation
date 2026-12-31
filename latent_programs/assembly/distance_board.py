"""Show equally spaced ranks including both extremes, with optional scoring data."""

import argparse
import json

import h5py
import numpy as np
from PIL import Image, ImageDraw

from .distance import Distances
from .distance_eval import REPORT, candidate, draw, reference
from .fetch import ROOT
from .local import FILE, Local
from .range_study import halves, overlap
from .range_words import unpack
from .render import view
from .weight_board import MUTED, OCHRE, PAPER, TEAL, text


def probes(r):
    i = r["id"]
    keep = halves(i)[1]
    with h5py.File(ROOT / "test0.h5") as f:
        p, seg = f["data"][i][keep], f["seg"][i][keep]
    _, dx, truth, moved = reference(p, seg)
    assert dx * 32 == r["shift_steps"]
    views = [view(moved, j, truth) for j in range(3)]
    frames = np.stack([v[0] for v in views])
    fg = np.stack([v[1] for v in views])
    return frames, fg, fg & (frames[..., 0] > frames[..., 2])


def gain(row):
    s = row["scores"]
    return s["repair"]["f1"] - s["old"]["f1"]


def paste(im, x, y, frames):
    for j, frame in enumerate(frames):
        patch = Image.fromarray(frame).crop((20, 20, 108, 108))
        im.paste(patch.resize((135, 135), Image.Resampling.NEAREST), (x + j * 137, y))


def make(refs):
    rows = sorted(json.loads(REPORT.read_text())["cases"], key=gain)
    with np.load(FILE) as w:
        model = Local(w)
    d = Distances()
    names = ["Original density", "50% cutoff", "Local repair"] + (
        ["Scoring surface"] if refs else []
    )
    im = Image.new("RGB", (171 + 422 * len(names), 1295), PAPER)
    art = ImageDraw.Draw(im)
    text(art, 29, 20, "One edit, three cameras, three surface rules", 34, True)
    text(
        art,
        30,
        78,
        "Sorted by change in 3D F1, including the largest loss and gain. Orange shows the same translated selection.",
        20,
        False,
        MUTED,
    )
    for j, name in enumerate(names):
        text(art, 363 + 422 * j, 128, name, 21, True, TEAL, "mt")
    for k, idx in enumerate(np.rint(np.linspace(0, len(rows) - 1, 6)).astype(int)):
        row = rows[idx]
        y = 170 + k * 180
        text(art, 26, y + 18, f"#{row['id']}", 21, True)
        text(
            art,
            26,
            y + 59,
            f"{gain(row):+.1%}",
            20,
            True,
            TEAL if gain(row) > 0 else OCHRE,
        )
        text(art, 26, y + 99, f"{row['command']:05b}", 17, False, MUTED)
        if refs:
            target, tmask, orange = probes(row)
            paste(im, 159 + 422 * 3, y, target)
        for j, key in enumerate(("old", "half", "repair")):
            s = row["scores"][key]
            records, _ = unpack(bytes.fromhex(row["program"]))
            method = "old" if any(name == key for name, _ in row["fallbacks"]) else key
            fused, parts, _ = candidate(model, d, records, method)
            frames, fg, sel = draw(parts, row["command"], row["shift_steps"] / 32)
            assert fused.body_count == s["bodies"]
            if refs:
                np.testing.assert_allclose(overlap(fg, tmask), s["shifted"])
                np.testing.assert_allclose(overlap(sel, orange), s["edit_views"])
            x = 159 + 422 * j
            paste(im, x, y, frames)
            suffix = "body" if s["bodies"] == 1 else "bodies"
            text(
                art,
                x + 203,
                y + 144,
                f"F1 {s['f1']:.1%}     Edit {s['paint']:.1%}     {s['bodies']} {suffix}",
                16,
                False,
                MUTED,
                "mt",
            )
    text(
        art,
        27,
        1256,
        "The five digits select parts 4 to 0. F1 and body count describe the combined rest mesh. Edit scores cover all three views.",
        17,
        False,
        MUTED,
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    im.save(ROOT / ("distance_ref.png" if refs else "distance.png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", action="store_true")
    make(p.parse_args().references)
