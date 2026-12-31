"""Keep every output from both unselected suites, with field-level interventions."""

import hashlib
import io
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from PIL import Image

from claims.data import ROOT as OLD
from discovery.hidden import interval
from discovery.review import tasks
from layout.place import axis_sign
from quality.report import collect
from tableau.grammar import offsets
from tableau.trials import cases

from .code import decode
from .data import ROOT
from .field import infer, quantize, solve, statistics
from .generate import constraints, plan

MODES = ["light", "coupled"]
COLS = [
    "plain_order",
    "detailed_order",
    "plain_size",
    "detailed_size",
    "color_visible",
    "pixels_changed",
    "other_observed_pixels_changed",
    "other_observed_pixels",
    "ambient_change",
    "clipped",
    "intersection",
]


def encode_png(a):
    out = io.BytesIO()
    Image.fromarray(a).save(out, format="PNG")
    return out.getvalue()


def pack(problem):
    return hashlib.sha256(
        json.dumps(problem, separators=(",", ":")).encode()
    ).hexdigest()


def boxes(p):
    b = []
    for g in p["nodes"]:
        anchors = [{"x": x, "y": y, "opacity": 31} for x, y, *_ in g["points"]]
        box = offsets({"angle": g["angle"], "parts": anchors})
        b.append(box * g["width"] / 100 + [g["x"], g["y"]])
    return np.stack(b)


def inspect(p, meta):
    b = boxes(p)
    ok = True
    for a, r, c in meta["relations"]:
        axis, sign = axis_sign(r)
        i, j = (a - 1, c - 1) if sign < 0 else (c - 1, a - 1)
        ok &= bool(b[i, 1, axis] < b[j, 0, axis])
    overlap = (
        np.minimum(b[None, :, 1], b[:, None, 1])
        > np.maximum(b[None, :, 0], b[:, None, 0])
    ).all(-1)
    return [int(ok), int(b.min() < 0 or b.max() > 256), int(np.triu(overlap, 1).any())]


def challenge(job):
    cv2.setNumThreads(1)
    key, (kind, terms, seed) = job
    prompt = " ".join(terms)
    result = []
    for mode in MODES:
        p, m = constraints(prompt, seed, mode=mode)
        if kind == "base":
            assert (p, m) == constraints(prompt, seed, lessons=False, mode=mode)
        z = infer(p)
        rev = {**p, "nodes": p["nodes"][::-1]}
        assert z == infer(rev)
        raw = encode_png(decode(z))
        result.append(
            (
                {
                    "kind": kind,
                    "terms": terms,
                    "seed": seed,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "observations": pack(p),
                    "code": pack(z),
                    "shape": inspect(p, m),
                    "setting": m["environment"],
                    "subjects": [
                        [v["noun"], v["pose"], pack(node["points"])]
                        for v, node in zip(m["entities"], p["nodes"], strict=True)
                    ],
                },
                raw,
            )
        )
    return key, result


def detailed(item):
    cv2.setNumThreads(1)
    a, b, c, seed, prompts = item
    problems = []
    pictures = []
    tests = []
    for prompt in prompts:
        p, m = constraints(prompt, seed)
        assert [e["noun"] for e in m["entities"]] == [a, b, c]
        assert [r[::2] for r in m["relations"]] == [[1, 2], [3, 2]]
        x, h = solve(p)
        pic = decode({"tokens": quantize(x)})
        problems.append((p, m, h))
        pictures.append(pic)
        tests.append(inspect(p, m))
    (plain, one, _), (detail, two, h), (green, three, h2) = problems
    assert plain["ambient"] == detail["ambient"] == green["ambient"]
    assert detail["nodes"][1:] == green["nodes"][1:]
    for u, v, w in zip(*(s["nodes"] for s in [plain, detail, green]), strict=True):
        assert all(v[k] == w[k] for k in v if k != "points")
        for i, j, k in zip(u["points"], v["points"], w["points"], strict=True):
            assert i[:4] == j[:4] == k[:4] and i[7:] == j[7:] == k[7:]
    assert all(
        a["pose"] == b["pose"] == c["pose"]
        for a, b, c in zip(*(t["entities"] for t in [one, two, three]), strict=True)
    )
    changed = (pictures[1] != pictures[2]).any(2)
    sibling = statistics(detail["nodes"][1:])[0][..., 0] > 0
    blocks = sibling.reshape(64, 2, 64, 2).any((1, 3)).repeat(4, 0).repeat(4, 1)

    def size(p):
        wh = np.ptp(boxes(p), axis=1).max(1)
        return int(wh[0] < wh[2] < wh[1])

    values = [
        tests[0][0],
        tests[1][0],
        size(plain),
        size(detail),
        int(changed.any()),
        int(changed.sum()),
        int((changed & blocks).sum()),
        int(blocks.sum()),
        float(abs(h - h2).mean()),
        max(t[1] for t in tests),
        max(t[2] for t in tests),
    ]
    return {
        "prompts": prompts,
        "seed": seed,
        "values": values,
        "entities": two["entities"],
        "relations": two["relations"],
    }, [encode_png(i) for i in pictures]


def save(folder, key, data):
    (folder / (key + ".json")).write_text(json.dumps(data, indent=1) + "\n")


def references():
    from pathlib import Path

    spec = json.loads(Path("quality/reference.json").read_text())
    rows = []
    for i, row in enumerate(spec["prompts"]):
        for seed in spec["seeds"]:
            d = {"row": i + 1, "seed": seed, "prompt": row["text"]}
            try:
                z = plan(row["text"], seed)
            except ValueError as err:
                d["unsupported"] = str(err)
            else:
                d["png"] = f"reference-{i + 1}-{seed}.png"
                (ROOT / d["png"]).write_bytes(encode_png(decode(z)))
            rows.append(d)
    assert len(rows) == 32
    save(ROOT, "references", rows)


def run():
    import contextlib

    references()
    roots = [ROOT, ROOT / "coupled"]
    for root in roots:
        root.mkdir(exist_ok=True)
    with ProcessPoolExecutor(
        3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        with contextlib.ExitStack() as stack:
            arcs = [
                stack.enter_context(ZipFile(root / "images.zip", "w")) for root in roots
            ]
            records = [{}, {}]
            for key, result in pool.map(challenge, tasks().items(), chunksize=3):
                for arc, rows, (info, raw) in zip(arcs, records, result, strict=True):
                    rows[key] = info
                    arc.writestr(ZipInfo(key + ".png"), raw)
                if len(records[0]) % 100 == 0:
                    print("suite", len(records[0]), flush=True)
        for root, rows in zip(roots, records, strict=True):
            paired = {}
            for r in rows.values():
                if r["kind"] == "pair":
                    paired.setdefault(r["seed"], []).append(r)
            assert len(paired) == 100
            assert all(
                len(a) == 2
                and a[0]["subjects"] == a[1]["subjects"]
                and a[0]["setting"] == a[1]["setting"]
                for a in paired.values()
            )
            save(root, "manifest", rows)
            save(root, "quality", collect(root, OLD))
            print(root, np.sum([r["shape"] for r in rows.values()], 0), flush=True)
        rows = []
        with ZipFile(ROOT / "triples.zip", "w") as arc:
            for i, (rec, pics) in enumerate(pool.map(detailed, cases(), chunksize=2)):
                rows.append(rec)
                for name, pic in zip(["plain", "detailed", "green"], pics, strict=True):
                    arc.writestr(ZipInfo(f"{i:03d}-{name}.png"), pic)
                if (i + 1) % 80 == 0:
                    print("triples", i + 1, flush=True)
        values = np.array([r["values"] for r in rows])
        means = values.reshape(80, 4, -1).mean(1)
        save(ROOT, "triples", rows)
        save(
            ROOT,
            "stats",
            {
                "columns": COLS,
                "totals": values.sum(0).tolist(),
                "means": interval(means),
                "size_change": interval(means[:, 3] - means[:, 2]),
                "sibling_changes": int((values[:, 6] > 0).sum()),
            },
        )
        print(values.sum(0), flush=True)


if __name__ == "__main__":
    run()
