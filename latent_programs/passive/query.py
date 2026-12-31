"""Exploratory follow-up. Compare four selectors with identical point forecasts."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from motion.front import draw
from tree.evaluate import average, iou, mark, project

from .evaluate import clicks, encoding
from .learn import DEV, HELD, ROOT, load_tracks
from .program import predict, prepare
from .select import matched, region


def audit(name):
    m = prepare(name)
    enc, f = encoding(m, name)
    tracks = load_tracks(name)
    with np.load(ROOT / f"{name}_eval.npz") as scene:
        links = scene["links"][-1][tuple(m["idx"])]
        cameras = scene["cameras"]
        query = scene["query"]
        matrices = scene["transforms"]
    test = np.arange(len(links)) >= len(m["mm"])
    rows = []
    frames = [(predict(m, h), 3 * h + j) for h in (1, 2) for j in range(3)]
    for qi, (i, ids) in enumerate(clicks(m["xyz"], links, matrices, test)):
        seed = m["neighbor"][i]
        proposed, _ = region(tracks, seed)
        choices = {
            "query": proposed,
            "nearest": matched(tracks[0], seed, proposed.sum()),
            "part": m["part"] == m["part"][seed],
            "space": m["space"] == m["space"][seed],
        }
        row = {"seed": int(seed), "sample": i, "scores": {}}
        for method, mask in choices.items():
            selection = mask[m["neighbor"]]
            tint = mark(enc, selection)
            edit = []
            for y, j in frames:
                cam = project(cameras[j], f)
                image, _ = draw(y, enc, cam)
                painted, support = draw(y, tint, cam)
                changed = (np.abs(image.astype(float) - painted).max(2) >= 32) & support
                target = (query[j] >= 0) & ids[query[j].clip(min=0)]
                edit.append(iou(changed, target))
                if j >= 6 and method in ("query", "nearest"):
                    Image.fromarray(painted).save(
                        ROOT / f"{name}_{j - 6}_{method}_{qi}.png"
                    )
            row["scores"][method] = {
                "size": int(mask.sum()),
                "group": iou(selection[test], ids[links[test]]),
                "edit": average(edit),
            }
        rows.append(row)
    scores = {
        method: {
            key: average([r["scores"][method][key] for r in rows])
            for key in ("group", "edit", "size")
        }
        for method in choices
    }
    print(name, scores, flush=True)
    return {"name": name, "scores": scores, "clicks": rows}


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(audit, DEV + HELD))
    held = rows[len(DEV) :]
    means = {
        method: {
            key: average([r["scores"][method][key] for r in held])
            for key in ("group", "edit", "size")
        }
        for method in held[0]["scores"]
    }
    print(means)
    Path("run/passive_queries.json").write_text(
        json.dumps({"held": means, "robots": rows}, indent=2, allow_nan=False) + "\n"
    )
