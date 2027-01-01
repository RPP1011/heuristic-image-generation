"""Full-frame scene reconstruction and a blocked missing-data control. See SCENES.md."""

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from tabby.program import signal
from vocab_evidence.features import unpad

from .catalog import ROOT, compact
from .cli import save
from .environment import fit_environment, visible_frame
from .library import Library
from .observe import Observer, frame, read_image

INDOOR = {
    "chair",
    "bed",
    "couch",
    "dining_table",
    "oven",
    "microwave",
    "refrigerator",
    "sink",
    "toilet",
    "tv",
}


def init():
    global lib, reader
    lib = Library()
    reader = Observer(lib)


def sample():
    records = json.loads((ROOT / "run/shared_vocab/photos.json").read_bytes())
    indoor = [x["uid"] for x in records if INDOOR.intersection(x["labels"])]
    rest = [x["uid"] for x in records if x["uid"] not in indoor]
    r = random.Random(601)
    return r.sample(indoor, 18), r.sample(rest, 18)


def run(args):
    uid, folder = args
    source = (
        ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png"
        if uid != "pandas"
        else folder / "pandas.png"
    )
    image = read_image(source)
    z, m = reader.encode(image, detail=True)
    where = folder / str(uid)
    save(where, lib, z, decisions=m)
    im, offset = frame(unpad(image))
    Image.fromarray(im).save(where / "observed.png")
    visible = visible_frame(lib, z, im.shape[:2], offset)
    x, y = offset.astype(int)
    h, w = im.shape[:2]
    roi = np.s_[y : y + h, x : x + w]
    yy, xx = np.mgrid[:h, :w]
    test = ((xx // 16 + 2 * (yy // 16)) % 5 == 0) & visible
    train = visible & ~test
    # Only the surface estimator is under test. Freeze the full-image
    # decisions. Re-estimate even the legacy color from training pixels.
    border = train & ((xx < 3) | (yy < 3) | (xx >= w - 3) | (yy >= h - 3))
    null = np.median(im[border if border.any() else train], axis=0)
    errors = {"flat": abs(im[test].astype("f") - null).mean()}
    for n in (0, 12, 64):
        env = fit_environment(im, offset, train, n)
        scene = lib.expand(
            {
                "vocabulary": lib.version,
                "instances": [],
                "environment": env,
                "background": null.tolist(),
            }
        )
        estimate = signal(scene, size=128).repeat(2, 0).repeat(2, 1)[roi]
        errors[str(n)] = abs(estimate[test] - im[test]).mean()
    return {
        "uid": uid,
        "decision": m["decision"],
        "instances": [r["concept"] for r in z["instances"]],
        "proposed": [
            r["concept"] for r in m.get("placement_check", {}).get("proposals", [])
        ],
        "regions": len(z.get("environment", {}).get("regions", [])),
        "bytes": len(compact(z).encode()),
        "test_pixels": int(test.sum()),
        "mae": {k: round(float(v), 3) for k, v in errors.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    rooms, other = sample()
    jobs = rooms + other
    if (options.folder / "pandas.png").exists():
        jobs += ["pandas"]
    rows = []
    with Pool(options.workers, initializer=init) as pool:
        for row in pool.imap(run, [(u, options.folder) for u in jobs]):
            rows.append(row)
            print(row["uid"], row["decision"], row["regions"], row["mae"], flush=True)
    result = {}
    for subset, label in [(rows[:18], "indoor"), (rows[18:36], "other")]:
        result[label] = {
            k: round(float(np.mean([r["mae"][k] for r in subset])), 3)
            for k in ("flat", "0", "12", "64")
        }
    (options.folder / "metrics.json").write_text(
        json.dumps({"summary": result, "images": rows}, indent=2) + "\n"
    )
    print(result)
