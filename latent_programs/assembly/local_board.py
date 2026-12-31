"""Show weights, the sharing intervention and a contact edit on the development table."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .fetch import ROOT
from .local import FILE, Local, extract
from .part_edit import articulate, revise
from .range_program import decode, encode
from .range_words import unpack
from .render import ANGLES, score, view
from .weight_board import MUTED, OCHRE, PAPER, TEAL, text

REPORT = Path("run/assembly_supports.json")


def inspect(model):
    import h5py

    from .local_study import tie
    from .rotate_data import shell

    with h5py.File(ROOT / "test0.h5") as f:
        ref = f["data"][545]
    obs = shell(ref)
    raw, trace = encode(model, obs)
    words, features, _ = extract(obs)
    sim = features @ model.bank.T
    words[:, 7] = sim.argmax(1)
    tied, events = tie(words, sim)
    order = trace["decoding_order"]
    records, _ = unpack(raw)
    assert np.array_equal(records[:, -1], words[order, 7])
    updates = [
        f"{i}={tied[j, 7]}" for i, j in enumerate(order) if tied[j, 7] != words[j, 7]
    ]
    xyz, ids, result = revise(model, raw, True, updates)
    moved, mask, pose = articulate(xyz, ids, 0, [0, 0, -32])
    assert np.array_equal(mask, (xyz != moved).any(1))
    index = model.index.astype(int)
    hits = index[:, :, 7] == 16
    axis = np.argmax(index[:, :, 3:6][hits], axis=1)
    return {
        "row": 545,
        "weights_sha256": hashlib.sha256(FILE.read_bytes()).hexdigest(),
        "observations": len(obs),
        "encoding": trace,
        "events_in_split_order": events,
        "cosine_in_decoded_order": sim[order][:, [15, 16, 53]].tolist(),
        "columns": [15, 16, 53],
        "training_16": {
            "parts": int(hits.sum()),
            "rows": int(hits.any(1).sum()),
            "longest_axis_xyz": np.bincount(axis, minlength=3).tolist(),
        },
        "initial": score(ref, decode(model, raw)[0]),
        "shared": score(ref, xyz),
        "program": result,
        "pose": pose,
        "moved": int(mask.sum()),
        "unchanged": int((~mask).sum()),
    }


def board(model, info):
    assert info["weights_sha256"] == hashlib.sha256(FILE.read_bytes()).hexdigest()
    raw = bytes.fromhex(info["program"]["after"])
    xyz, ids = decode(model, raw)
    records, _ = unpack(raw)
    moved, chosen, pose = articulate(xyz, ids, 0, info["pose"]["spin"]["degrees"])
    assert pose["spin"] == info["pose"]["spin"]
    im = Image.new("RGB", (1130, 824), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 32, 24, "One learned shape, four independent supports", 33, True)
    text(
        d,
        33,
        77,
        "Development object 545    /    20-byte shape program    /    3 fixed cameras",
        19,
        False,
        MUTED,
    )
    for j, (az, el) in enumerate(ANGLES):
        text(d, 451 + 259 * j, 123, f"{az}°  /  {el:+}°", 17, True, TEAL, "mt")
    rows = [
        (
            "Share shape 16",
            "Tie four matching boxes.",
            "The top uses shape 49.",
            xyz,
            records[ids, 6] == 16,
        ),
        (
            "Select part 0",
            "Only one instance is orange.",
            "It is hidden in the first view.",
            xyz,
            chosen,
        ),
        (
            "Rotate by −32°",
            f"{info['moved']:,} points rotate together.",
            f"{info['unchanged']:,} points stay fixed.",
            moved,
            chosen,
        ),
    ]
    for i, (title, a, b, points, paint) in enumerate(rows):
        y = 155 + i * 206
        text(d, 32, y + 48, title, 24, True, OCHRE)
        text(d, 33, y + 90, a, 17)
        text(d, 33, y + 117, b, 17)
        for j in range(3):
            patch = Image.fromarray(view(points, j, paint)[0]).crop((22, 35, 106, 101))
            im.paste(
                patch.resize((252, 198), Image.Resampling.NEAREST), (325 + 259 * j, y)
            )
    text(
        d,
        32,
        789,
        "The pivot comes from the closest surfaces. The rotation is a manual command.",
        17,
        False,
        MUTED,
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    im.save(ROOT / "supports.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--measure", action="store_true", help="recompute the trace from test0.h5"
    )
    args = p.parse_args()
    with np.load(FILE) as w:
        model = Local(w)
    if args.measure:
        REPORT.write_text(json.dumps(inspect(model), indent=2, allow_nan=False) + "\n")
    board(model, json.loads(REPORT.read_text()))


if __name__ == "__main__":
    main()
