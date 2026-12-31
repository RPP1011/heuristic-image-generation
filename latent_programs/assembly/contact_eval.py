"""Measure matched samples after candidate generation, with fresh reference identities."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .bench import cohort
from .coherence import metrics
from .contact import MODES, RESULT
from .program import WEIGHTS, Vocabulary, points, unpack
from .sample import images, overlaps

SCORES = Path("run/assembly_contact_scores.json")


def measure(xyz):
    masks = images(xyz)
    return metrics(xyz, masks), masks


def summarize(rows):
    stats = {}
    idx = np.random.default_rng(914).integers(len(rows), size=(10000, len(rows)))
    for mode in MODES:
        stats[mode] = {}
        for key in rows[0][mode]:
            x = np.array([row[mode][key] for row in rows])
            y = np.array([row["attach"][key] for row in rows])
            gain = x - y if key in ("loose2d", "loose3d") else y - x
            stats[mode][key] = {"mean": float(x.mean()), "gain": float(gain.mean())}
            if key in ("loose2d", "loose3d"):
                stats[mode][key].update(
                    interval=np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
                    wins=int((gain > 0).sum()),
                )

    def avg(mode, key):
        return stats[mode][key]["mean"]

    flags = {
        key: bool(
            avg("attach", key) <= 0.8 * avg("random", key)
            and stats["random"][key]["interval"][0] > 0
        )
        for key in ("loose3d", "loose2d")
    }
    flags.update(
        area=avg("attach", "area") >= 0.95 * avg("random", "area"),
        distance=avg("attach", "closest") >= 0.90 * avg("random", "closest"),
    )
    for key in ("sample_to_test", "test_to_sample"):
        flags[key] = avg("attach", key) >= avg("random", key) - 0.01
    flags["retained"] = all(flags.values())
    flags["comparative"] = flags["retained"] and all(
        stats[m][k]["interval"][0] > 0
        for m in ("closest", "seam")
        for k in ("loose3d", "loose2d")
    )
    return stats, flags


def run():
    rows = json.loads(RESULT.read_text())["rows"]
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    ids, refs = zip(*cohort("test", 256)[128:], strict=True)
    assert len(ids) == 128 and not set(ids).intersection(
        r["id"] for r in json.loads(Path("run/assembly_test.json").read_text())["cases"]
    )
    codes = list(dict.fromkeys(r[m] for r in rows for m in MODES))
    print(len(codes), "codes to render", flush=True)

    def draw(code):
        q = unpack(bytes.fromhex(code))
        assert (model.index != q).sum(1).min() == 5
        return points(model.decode(q))[0]

    with ProcessPoolExecutor(max_workers=3) as pool:
        results = dict(zip(codes, pool.map(measure, map(draw, codes)), strict=True))
        targets = np.stack(list(pool.map(images, refs)))
    scores = [{} for r in rows]
    for m in MODES:
        sims = overlaps(np.stack([results[r[m]][1] for r in rows]), targets)
        for i, r in enumerate(rows):
            c = next(v for v in r["candidates"] if v["hex"] == r[m])
            scores[i][m] = {
                **results[r[m]][0],
                "closest": c["closest"],
                "field_slots": c["field_slots"],
                "sample_to_test": float(sims[i].max()),
                "test_to_sample": float(sims[:, i].max()),
            }
    stats, flags = summarize(scores)
    print(json.dumps(stats, indent=1), flags)
    SCORES.write_text(
        json.dumps(
            {
                "summary": stats,
                "gates": flags,
                "distinct": {m: len({r[m] for r in rows}) for m in MODES},
                "test_ids": ids,
                "rows": scores,
            },
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
