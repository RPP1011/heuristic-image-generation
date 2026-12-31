"""Replay stored source and updated codes. Only --references opens scoring surfaces."""

import argparse
import json

import h5py
import numpy as np
from PIL import Image, ImageDraw

from .fetch import ROOT
from .local import FILE, Local
from .persist_eval import REPORT, questions, shift
from .range_program import decode
from .range_study import overlap
from .render import view
from .rotate_data import split
from .rotor import unpack_rotation
from .weight_board import MUTED, OCHRE, PAPER, TEAL, text


def read(model, r):
    """Recreate selected outputs from stored program bytes and one address."""
    c = r["codes"]
    dx = r["shift_steps"] / 32
    piece = r["components"][0]["source"]
    pose = unpack_rotation(bytes.fromhex(c["pose"]))
    result = {}
    for key, raw, index in [
        ("source", "source", piece),
        ("replay", "source", piece),
        ("shape", "fresh", c["matches"]["shape"]["match"][piece]),
        ("refresh", "refresh", c["update"]["old_to_new"][piece]),
    ]:
        xyz, ids = decode(model, bytes.fromhex(c[raw]))
        mask = ids == index
        if key != "source":
            assert mask.sum() == r["views"][key]["count"]
            xyz = shift(xyz, mask, dx, pose)
        result[key] = (xyz, mask)
    return result


def reference(r):
    i = r["id"]
    with h5py.File(ROOT / "test0.h5") as f:
        p, seg = f["data"][i], f["seg"][i]
    t = split(i, p)
    a, b = t.source_ids, t.reference_ids
    tests, _ = questions(p[a], p[b], seg[a], seg[b])
    _, index, mask = tests[0]
    assert index == r["components"][0]["sample"]
    return shift(p[b], mask, r["shift_steps"] / 32, t.rotation), mask


def render(data):
    panels = [view(data[0], j, data[1]) for j in range(3)]
    rgb = np.stack([v[0] for v in panels])
    fg = np.stack([v[1] for v in panels])
    return rgb, fg, fg & (rgb[..., 0] > rgb[..., 2])


def ranks(rows):
    eligible = [r for r in rows if r["multiple"]]
    eligible.sort(key=lambda r: np.mean(r["views"]["refresh"]["paint"]))
    return [
        eligible[k] for k in np.rint(np.linspace(0, len(eligible) - 1, 5)).astype(int)
    ]


def board(model, rows, mode, refs):
    show = ranks(rows)
    methods = ["source", "replay", "shape", "refresh"]
    if refs:
        methods.append("target")
    labels = {
        "source": "Initial selection",
        "replay": "Keep the shape",
        "shape": "Rediscover and match",
        "refresh": "Preserve the cuts",
        "target": "Scoring surface",
    }
    im = Image.new("RGB", (175 + 398 * len(methods), 197 + len(show) * 184), PAPER)
    d = ImageDraw.Draw(im)
    tag = "Depth" if mode == "depth" else "RGB silhouettes"
    text(d, 27, 23, f"{tag}   /   Can an edit follow a part?", 32, True)
    text(
        d,
        28,
        75,
        "A single click selects the orange part. The object turns, then we show the translated selection from three cameras.",
        18,
        False,
        MUTED,
    )
    for j, key in enumerate(methods):
        text(d, 354 + j * 398, 120, labels[key], 20, True, TEAL, "mt")
    for k, r in enumerate(show):
        y = 157 + k * 184
        generated = read(model, r)
        if refs:
            generated["target"] = reference(r)
        panels = {key: render(data) for key, data in generated.items()}
        c = r["codes"]
        addr = r["components"][0]["source"]
        new = c["update"]["old_to_new"][addr]
        text(d, 27, y + 27, f"#{r['id']}", 21, True)
        text(d, 27, y + 67, f"Part {addr} → {new}", 16, True, OCHRE)
        text(d, 27, y + 97, f"ΔX {r['shift_steps']:+d}/32", 16, False, MUTED)
        for j, key in enumerate(methods):
            rgb, fg, orange = panels[key]
            x = 160 + j * 398
            if key == "source":
                legend = f"Pose error {r['angle']:.1f}°"
            elif key == "target":
                legend = "Held out from both observations"
            else:
                stats = r["views"][key]
                if refs:
                    np.testing.assert_allclose(
                        overlap(fg, panels["target"][1]), stats["iou"]
                    )
                    np.testing.assert_allclose(
                        overlap(orange, panels["target"][2]), stats["paint"]
                    )
                legend = f"Edit {np.mean(stats['paint']):.1%}     Shape {np.mean(stats['iou']):.1%}"
            for v, frame in enumerate(rgb):
                tile = (
                    Image.fromarray(frame)
                    .crop((18, 18, 110, 110))
                    .resize((128, 128), Image.Resampling.NEAREST)
                )
                im.paste(tile, (x + 130 * v, y))
            text(d, x + 194, y + 139, legend, 17, False, MUTED, "mt")
    text(
        d,
        27,
        im.height - 35,
        "Five evenly spaced ranks by updated edit overlap among objects with disconnected parts sharing a label.",
        17,
        False,
        MUTED,
    )
    im.save(ROOT / f"persist_{mode}{'_ref' if refs else ''}.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", action="store_true")
    args = p.parse_args()
    with np.load(FILE) as weights:
        model = Local(weights)
    ROOT.mkdir(exist_ok=True, parents=True)
    for mode, item in json.loads(REPORT.read_text()).items():
        board(model, item["cases"], mode, args.references)


if __name__ == "__main__":
    main()
