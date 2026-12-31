"""Separate development-only readout of category retention after cell transfer."""

import argparse
import json
from pathlib import Path

import numpy as np

from regions.mix import mix, replay
from regions.model import RegionModel


def prepare(model, label):
    graft, bits, trace = mix(model, label)
    decoded, original_bits = replay(model, json.loads(json.dumps(trace)))
    assert np.array_equal(graft, decoded) and np.array_equal(bits, original_bits)
    key = str(trace["host"])
    original = model.bank["c" + key]
    y, x, _, _ = np.array(trace["cells"]).T
    scrambled = graft.copy()
    scrambled[y, x] = graft[y, x][np.random.default_rng(711).permutation(len(x))]
    h, w = original.shape[:2]
    prog = {
        "resolution": 512,
        "background": 215,
        "layers": [
            {
                "annotation": "probe",
                "color": None,
                "flip": False,
                "center": [0.5, 0.5],
                "size": [0.82 * w / max(h, w), 0.82 * h / max(h, w)],
            }
        ],
    }
    view = {}
    model.bank["mprobe"] = bits
    for name, code in [("host", original), ("aligned", graft), ("shuffled", scrambled)]:
        model.bank["cprobe"] = code
        view[name] = model.render(prog)
    del model.bank["cprobe"], model.bank["mprobe"]
    return view, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cache/grafts"))
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    if not args.score:
        model = RegionModel()
        for i, label in enumerate(sorted(model.classes)):
            view, trace = prepare(model, label)
            for name, image in view.items():
                image.save(dest / f"{i:02d}-{name}.png")
            (dest / f"{i:02d}.json").write_text(json.dumps(trace))
        return
    from mmdet.apis import inference_detector, init_detector

    det = init_detector(
        Path("geneval/config_path.txt").read_text().strip(),
        str(next(Path("models").glob("mask2former*.pth"))),
        device="cuda:0",
    )
    records = []
    for file in sorted(dest.glob("[0-9][0-9].json")):
        meta = json.loads(file.read_text())
        row = {k: meta[k] for k in ["label", "host", "donor", "actual_fraction"]}
        idx = list(det.CLASSES).index(meta["label"])
        for kind in ["host", "aligned", "shuffled"]:
            boxes = inference_detector(det, str(dest / f"{file.stem}-{kind}.png"))[0]
            row[kind] = float(boxes[idx][:, 4].max(initial=0.0))
        records.append(row)
    assert len(records) == 80
    print(
        {
            key: sum(r[key] >= 0.3 for r in records)
            for key in ("host", "aligned", "shuffled")
        }
    )
    (dest / "readout.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
