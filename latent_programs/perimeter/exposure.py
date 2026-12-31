"""A causal test of the two directions of interaction in the scene solver."""

import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from confluence.code import decode
from confluence.field import EDGE, OBS, TIE, statistics
from confluence.trials import encode_png, pack, save
from discovery.hidden import interval
from discovery.review import tasks
from harmonics.choice import quantize
from harmonics.field import condition as details
from harmonics.field import contrasts, solve
from harmonics.trials import paired, sha
from quality.report import collect

from .data import ROOT
from .generate import constraints
from .light import condition

OUT = ROOT / "relit"


def probe(p):
    q = condition(p)
    x, _ = solve(q)
    coeff = details(x, contrasts(q["nodes"]))
    return x, {"tokens": quantize(x, coeff, linked=True).tolist()}


def response(p, inside, far):
    x, z = probe(p)
    image = decode(z)
    y, w = probe(
        {**p, "ambient": np.rint(0.8 * np.array(p["ambient"])).astype(int).tolist()}
    )
    alt = decode(w)
    scores = {}
    for name, a, b, mask in [
        ("field", x, y, inside),
        ("pixels", image, alt, inside.repeat(2, 0).repeat(2, 1)),
    ]:
        for region, selector in [("in", mask), ("out", ~mask)]:
            u = a[selector].mean(1)
            v = b[selector].mean(1)
            scores[f"{name}_{region}_response"] = float(
                (u - v).mean() / max(1.0e-8, 0.2 * u.mean())
            )
            scores[f"{name}_{region}_error"] = float(np.abs(0.8 * u - v).mean())
    other = deepcopy(p)
    for g in other["nodes"]:
        pts = np.array(g["points"])
        pts[:, 4:] = np.rint(0.8 * pts[:, 4:])
        g["points"] = pts.tolist()
    x2, _ = solve(condition(other))
    delta = np.abs(x - x2).mean(2)
    for name, selector in [("in", inside), ("out", ~inside), ("far", far)]:
        scores["reverse_" + name] = float(delta[selector].mean())
    return z, encode_png(image), scores, sha(encode_png(alt))


def job(item):
    cv2.setNumThreads(1)
    key, (kind, terms, seed) = item
    prompt = " ".join(terms)
    p, m = constraints(prompt, seed, mode="relit")
    if kind == "base":
        assert (p, m) == constraints(prompt, seed, False, mode="relit")
    plain = {k: v for k, v in p.items() if k != "light_reference"}
    count = statistics(p["nodes"])[0][..., 0]
    inside = count > 0
    far = cv2.distanceTransform((~inside).astype("u1"), cv2.DIST_L1, 3) > 4
    assert far.any() and inside.any()
    weight = OBS * count[inside] / (OBS * count[inside] + 4 * EDGE + TIE)
    z, old, a, dark0 = response(plain, inside, far)
    u, new, b, dark1 = response(p, inside, far)
    r = {
        "occupied": float(inside.mean()),
        "direct": float(weight.mean()),
        "plain": a,
        "relit": b,
        "plain_code": pack(z),
        "plain_image": sha(old),
        "dimmed": [dark0, dark1],
        "observations": pack(p),
        "code": pack(u),
        "sha256": sha(new),
    }
    return key, r, new


def analyze(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for key, (kind, terms, seed) in tasks().items():
        r = rows[key]
        groups[kind][seed if kind == "pair" else terms[0]].append(
            [
                r["occupied"],
                r["direct"],
                *r["plain"].values(),
                *r["relit"].values(),
                *[v - r["plain"][k] for k, v in r["relit"].items()],
            ]
        )
    names = ["occupied", "direct"] + [
        pre + "_" + k for pre in ["plain", "relit", "change"] for k in r["plain"]
    ]
    return {
        kind: dict(
            zip(
                names,
                interval(np.array([np.mean(g, 0) for g in grouped.values()])),
                strict=True,
            )
        )
        for kind, grouped in groups.items()
    }


def run():
    OUT.mkdir(exist_ok=True)
    records = {}
    with (
        ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool,
        ZipFile(OUT / "images.zip", "w") as arc,
    ):
        for key, row, raw in pool.map(job, tasks().items(), chunksize=2):
            records[key] = row
            arc.writestr(ZipInfo(key + ".png"), raw)
            if len(records) % 40 == 0:
                print(len(records), flush=True)
    save(OUT, "measurements", records)
    save(OUT, "exposure", analyze(records))


def check():
    old = json.loads((ROOT / "manifest.json").read_text())
    rows = json.loads((OUT / "measurements.json").read_text())
    manifest = {}
    for key, r in rows.items():
        orig = old[key]
        assert r["plain_code"] == orig["code"] and r["plain_image"] == orig["sha256"]
        manifest[key] = {k: v for k, v in orig.items() if k != "changed_tokens"} | {
            k: r[k] for k in ("observations", "code", "sha256")
        }
    save(OUT, "manifest", manifest)
    save(OUT, "quality", collect(OUT, ROOT))
    save(OUT, "incremental", paired(ROOT, OUT))


if __name__ == "__main__":
    run()
    if (ROOT / "manifest.json").exists():
        check()
