"""Fixed address replay with separate simulator scoring. Run from latent_programs."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import crossing, locked, source, strip, thread, thread_patch, thread_truth
from . import view3d as v
from .return_eval import TINT
from .shield_data import DIGESTS
from .shield_report import paired

CACHE = source.ROOT / "thread"
OUT = Path("run/motion_thread")
METHODS = ("screen", "direct", "chain", "consensus", "patch")
TIMES = (5, 11, 17, 23)
STAGES = {"pilot": (6,), "study": (7, 9), "fresh": (10,)}


def evaluate(base, edit, xy, mask):
    delta = np.abs(edit.astype(np.int16) - base).sum(2)
    local = mask & (((v.PIXELS - xy) ** 2).sum(2) <= 36)
    peak = int(delta.max())
    hit = int(delta[local].max(initial=0)) >= 8
    if peak < 8:
        return [0.0, 0.0, 128.0, False, peak]
    total = delta.sum()
    center = (delta[..., None] * v.PIXELS).sum((0, 1)) / total
    return [
        round(float(delta[local].sum() / total), 5),
        round(float(delta[mask].sum() / total), 5),
        round(float(np.linalg.norm(center - xy)), 4),
        bool(hit),
        peak,
    ]


def compile_edits(images, clicks):
    scene = strip.encode(images)
    model = strip.read(scene)
    tracks, traces = thread.track(images, clicks)
    tracks["patch"] = thread_patch.track(images, clicks)
    commands = []
    ids = []
    for k, p in enumerate(clicks):
        codes = {m: thread.encode(tracks[m][k]) for m in METHODS}
        selections = [thread.bind(model, codes[m]) for m in METHODS]
        for code, selected in zip(codes.values(), selections, strict=True):
            assert len(np.unique(selected)) == 64
            np.testing.assert_allclose(thread.decode(code)[1], p, atol=0.25)
        commands.append({"click": p.tolist(), "codes": codes, "routes": traces[k]})
        ids.extend(selections)
    return scene, model, commands, ids


def render(model, t, ids):
    cloud, gain = crossing.move(
        model.cloud, model.speed, model.src, model.o, model.r, t
    )
    return locked.draw(
        cloud, model.o, model.r, model.src, model.src[0], ids, TINT, gain=gain
    )


def run(job):
    key, s = job
    cv2.setNumThreads(1)
    q = thread_truth.probes(s, count=12)
    raw, model, commands, ids = compile_edits(s["rgb"][crossing.TIMES], q["clicks"])
    (CACHE / (key + ".hlm")).write_bytes(raw)
    views = []
    for t in TIMES:
        base, edits = render(model, t, ids)
        rows = []
        for k, cmd in enumerate(commands):
            label = int(q["labels"][k])
            target = q["xy"][k, t]
            seen = bool(q["visible"][k, t])
            previous = crossing.TIMES[(crossing.TIMES > 3) & (crossing.TIMES < t)]
            gap = previous[q["blocked"][k, previous]]
            rows.append(
                {
                    "xy": target.round(4).tolist(),
                    "label": label,
                    "dynamic": bool(q["dynamic"][k]),
                    "seen": seen,
                    "blocked": bool(q["blocked"][k, t]),
                    "gap": gap.tolist(),
                    "scores": {
                        m: evaluate(
                            base,
                            edits[k * len(METHODS) + j],
                            target,
                            s["seg"][t] == label,
                        )
                        for j, m in enumerate(METHODS)
                    },
                }
            )
        views.append({"t": t, "mae": v.metrics(s["rgb"][t], base)["mae"], "rows": rows})
    result = {
        "key": key,
        "id": s["id"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "commands": commands,
        "views": views,
    }
    (CACHE / (key + ".json")).write_text(json.dumps(result, allow_nan=False) + "\n")
    print(key, len(commands), flush=True)
    return result


def collect(scene):
    out = {}

    def add(group, values):
        out.setdefault(group, []).append(values)

    for k in range(len(scene["commands"])):
        blocked = None
        returned = clean = False
        persistent = []
        for view in scene["views"]:
            row = view["rows"][k]
            scores = row["scores"]
            if row["blocked"]:
                blocked = scores
                add("blocked", [float(scores[m][4] < 8) for m in METHODS])
            if not row["seen"]:
                continue
            local = [scores[m][0] for m in METHODS]
            hits = [float(scores[m][3]) for m in METHODS]
            persistent.append(hits)
            if view["t"] == 5:
                add("early", local)
                continue
            add("local", local)
            add("dynamic" if row["dynamic"] else "static", local)
            add("instance", [scores[m][1] for m in METHODS])
            add("error", [scores[m][2] for m in METHODS])
            add("hit", hits)
            add("weak", [float(scores[m][4] < 8) for m in METHODS])
            if row["gap"] and not returned:
                add("return", local)
                add("return_hit", hits)
                returned = True
            if blocked and not clean:
                add(
                    "clean",
                    [float(blocked[m][4] < 8 and scores[m][3]) for m in METHODS],
                )
                clean = True
        if len(persistent) == 4:
            add("all_four", np.prod(persistent, axis=0))
    return out


def summary(scenes, choice=None):
    samples = [collect(s) for s in scenes]
    stats = {}
    for metric in sorted(set().union(*samples)):
        rows = [s[metric] for s in samples if metric in s]
        values = np.array([np.mean(r, axis=0) for r in rows])
        stats[metric] = {
            "n": len(rows),
            "cases": sum(map(len, rows)),
            "means": dict(zip(METHODS, values.mean(0).tolist(), strict=True)),
        }
        print(metric, len(rows), sum(map(len, rows)), np.round(values.mean(0), 4))
    if choice is None:
        choice = max(METHODS[1:], key=stats["local"]["means"].get)
    for metric, item in stats.items():
        x = np.array([np.mean(s[metric], axis=0) for s in samples if metric in s])
        item["gain"] = {
            m: paired(x[:, METHODS.index(choice)] - x[:, j])
            for j, m in enumerate(METHODS)
        }
    return {"choice": choice, "scores": stats}


def file(stage):
    return OUT.with_name(OUT.name + "_" + stage + ".json")


def passed(stats):
    d = stats["scores"]["local"]["gain"]
    return (
        d["screen"]["ci"][0] > 0
        and d["direct"]["ci"][0] > 0
        and d["chain"]["mean"] >= -0.01
    )


def jobs(shards):
    for shard in shards:
        for i, s in enumerate(source.scenes("test", shard, diagnostic=True)):
            yield f"{shard}_{i:02d}", s


def main(stage):
    choice = None
    known = set()
    if stage != "pilot":
        pilot = json.loads(file("pilot").read_text())
        choice = pilot["summary"]["choice"]
        known.update(s["id"] for s in pilot["scenes"])
        if pilot["summary"]["scores"]["local"]["gain"]["screen"]["mean"] < 0.02:
            raise SystemExit("Pilot failed")
    if stage == "fresh":
        study = json.loads(file("study").read_text())
        if not passed(study["summary"]):
            raise SystemExit("Study failed")
        known.update(s["id"] for s in study["scenes"])
        known.update(
            s["id"]
            for s in json.loads(Path("run/motion_refine_confirm.json").read_text())[
                "scenes"
            ]
        )
        for shard in range(6):
            source.get("test", shard)
            known.update(s["id"] for s in source.scenes("test", shard))
    expected = {
        **DIGESTS,
        9: Path("run/motion_crossing_shard.sha256").read_text().split()[0],
    }
    if file(stage).exists():
        expected.update(
            {
                int(k): v
                for k, v in json.loads(file(stage).read_text())["shards"].items()
            }
        )
    shards = {i: source.get("test", i) for i in STAGES[stage]}
    for i, digest in shards.items():
        assert expected.get(i, digest) == digest
    CACHE.mkdir(parents=True, exist_ok=True)
    inputs = list(jobs(shards))
    ids = {s["id"] for _, s in inputs}
    assert len(ids) == len(inputs) <= 16 * len(shards) and not ids.intersection(known)
    with ProcessPoolExecutor(3) as pool:
        records = list(pool.map(run, inputs))
    stats = summary(records, choice)
    result = {"shards": shards, "summary": stats, "scenes": records}
    file(stage).write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(stats["choice"], stats["scores"]["local"]["gain"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    main(p.parse_args().stage)
