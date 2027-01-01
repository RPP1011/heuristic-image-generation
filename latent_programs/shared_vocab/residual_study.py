"""Discover polygon motifs on the frozen RGB split, then test local predictions."""

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from vocab_evidence.features import content_box

from .catalog import ROOT
from .grounding import source_map
from .library import Library
from .mining import (
    discover,
    feature,
    grid_feature,
    grid_tile,
    lattices,
    responses,
    runs,
    template,
    tiles,
    unit,
    variants,
)
from .motifs import bounds
from .observe import Observer, frame, read_image
from .residual import reverse_map
from .structure import structural_latent

RECORDS = ROOT / "run/shared_vocab"
# Assigned to the learned outlines after visual inspection. These names never
# participate in proposal generation, registration, pooling or scoring.
NAMES = [
    [
        "banded row",
        "narrow double bars",
        "diagonal bands",
        "wide bands",
        "pinstripes",
        "slanted double bars",
    ],
    ["dotted grid", "staggered bars", "diagonal lattice"],
]


def photo(uid):
    return read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png")


def hide(shape):
    y, x = np.indices(shape[:2])
    return (x // 5 + 2 * (y // 5)) % 7 == 0


def screen(job):
    uid, test = job
    rgb = photo(uid)
    crop = content_box(rgb)
    x, y, r, b = crop
    observed, offset = frame(rgb[y:b, x:r])
    trace = {}
    z = structural_latent(
        "screen", [], observed, offset, np.ones(observed.shape[:2], bool), trace
    )
    source = source_map(rgb, crop, observed, offset, trace, z)
    rows = [[uid, *r] for r in runs(rgb, source, forecast=test)]
    grids = [
        [uid, *r]
        for r in lattices(rgb, source, hidden=hide(rgb.shape) if test else None)
    ]
    return rows, grids


def init():
    global reader
    reader = Observer(Library())


def maps(job):
    uid, path = job
    z, meta = reader.encode(photo(uid))
    (path / f"{uid}.json").write_text(json.dumps([z, meta["source"]]))


def shortlist(folder, ids, test, workers):
    with Pool(workers) as pool:
        a, b = zip(
            *pool.imap(screen, [(uid, test) for uid in ids], chunksize=4), strict=True
        )
    for k, rows in enumerate((a, b)):
        rows = [r for group in rows for r in group]
        path = folder / (
            ("held.json" if test else "training.json")
            if k == 0
            else ("grid_blind.json" if test else "grid_train.json")
        )
        path.write_text(json.dumps(rows))


def candidates(folder, ids, grid, test):
    name = (
        ("grid_blind" if test else "grid_train")
        if grid
        else ("held" if test else "training")
    )
    rows = json.loads((folder / (name + ".json")).read_bytes())
    results = []
    for uid, *run in rows:
        if uid not in ids:
            raise ValueError("Wrong data split")
        _z, source = json.loads((folder / "maps" / f"{uid}.json").read_bytes())
        rgb = photo(uid)
        x, y, r, b = bounds(run, grid)
        if test and not grid:
            if run[1]:
                b += run[-1]
            else:
                r += run[-1]
        if not reverse_map(source)[y:b, x:r].all():
            continue
        a = (
            grid_feature(rgb, run, hide(rgb.shape) if test else None)
            if grid
            else feature(rgb, run)
        )
        results.append((uid, run, a))
    return results


def evaluate(bank, items, grid):
    if not items or not bank:
        return []
    profiles = [template(row["polygons"]) for row in bank]
    scores, phases = responses(np.stack([r[2] for r in items]), profiles, grid)
    outputs = []
    for j, (uid, run, q) in enumerate(items):
        i = int(scores[j].argmax())
        if scores[j, i] < 0.59:
            continue
        rgb = photo(uid)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
        _, axis, x, y, p = run
        if grid:
            mask = hide(rgb.shape)
            actual = gray[y : y + 3 * p, x : x + 3 * p]
            test = mask[y : y + 3 * p, x : x + 3 * p]
            if test.sum() < 5:
                continue
            local = grid_tile(rgb, run, mask)
        else:
            actual = (gray.T if axis else gray)[y : y + p, x + 4 * p : x + 5 * p]
            test = np.ones_like(actual, dtype=bool)
            local = tiles(rgb, run).mean(0)
        truth = unit(actual[test][None, :])

        def corr(tile, test=test, truth=truth):
            predicted = np.tile(tile, (3, 3)) if grid else tile
            return round(float((unit(predicted[test][None, :]) * truth).sum()), 5)

        def estimate(index, j=j, p=p):
            profile = variants(profiles[index], grid)[phases[j, index]]
            return corr(cv2.resize(profile, (p, p), interpolation=cv2.INTER_AREA))

        outputs.append(
            {
                "uid": uid,
                "run": run,
                "name": bank[i]["name"],
                "agreement": round(float(scores[j, i]), 4),
                "dictionary": estimate(i),
                "single": estimate(0),
                "local_average": corr(local),
                "pixels": int(test.sum()),
            }
        )
    return outputs


def report(rows):
    ids = sorted({r["uid"] for r in rows})
    return {
        "images": len(ids),
        "probes": len(rows),
        "by_profile": dict(Counter(r["name"] for r in rows)),
        **{
            key: round(
                float(
                    np.mean(
                        [
                            np.mean([r[key] for r in rows if r["uid"] == uid])
                            for uid in ids
                        ]
                    )
                ),
                4,
            )
            for key in ("dictionary", "single", "local_average")
            if ids
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--reuse", action="store_true")
    cli.add_argument("--workers", default=3, type=int)
    args = cli.parse_args()
    root = args.cache
    (root / "maps").mkdir(exist_ok=True, parents=True)
    split = json.loads((ROOT / "run/vocab_evidence/evaluation.json").read_bytes())
    train = split["training_ids"]
    test = [r["uid"] for r in split["test"]]
    assert not set(train) & set(test)
    if not args.reuse:
        shortlist(root, train, False, args.workers)
        shortlist(root, test, True, args.workers)
        needed = {
            r[0]
            for name in ("held", "training", "grid_train", "grid_blind")
            for r in json.loads((root / (name + ".json")).read_bytes())
        }
        with Pool(args.workers, initializer=init) as pool:
            pool.map(maps, [(uid, root / "maps") for uid in sorted(needed)])
    data = {"training": len(train), "test": len(test)}
    bank = []
    for grid, key in enumerate(("row", "grid")):
        a = candidates(root, set(train), bool(grid), False)
        b = candidates(root, set(test), bool(grid), True)
        learned = discover(a, grid=bool(grid))
        for i, row in enumerate(learned):
            name = NAMES[grid][i] if i < len(NAMES[grid]) else f"{key} motif {i}"
            row.update(grid=bool(grid), name=name.replace(" ", "_"))
        bank.extend(learned)
        results = evaluate(learned, b, bool(grid))
        stats = report(results)
        print(key, len(a), len(b), len(learned), stats, flush=True)
        data[key] = {
            "training_regions": len(a),
            "training_images": len({r[0] for r in a}),
            "eligible_test_regions": len(b),
            "summary": stats,
            "results": results,
            "training_locations": [[uid, *run] for uid, run, _ in a],
        }
    args.out.mkdir(exist_ok=True, parents=True)
    for name, record in (("motifs", bank), ("residual_study", data)):
        (args.out / (name + ".json")).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
