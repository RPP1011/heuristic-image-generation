"""Fit per-pose maps and materials from the same frozen three observations."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import cv2
import numpy as np

from affinity.fit import pool
from contours.fit import XY, average, register
from knowledge.fetch import digest
from recurrence.data import ROOT as PRIOR
from recurrence.fit import view
from transport.register import bind, warp

from .data import FIXED, ROOT
from .mesh import PITCH, SIDE, Q, bound, evaluate, project


def folding(moves):
    y, x = np.gradient(moves, axis=(1, 2))
    det = (1 + x[..., 0]) * (1 + y[..., 1]) - x[..., 1] * y[..., 0]
    return float((det <= 0).mean()), float(det.min())


def constrain(moves):
    axes = np.arange(0, SIDE + 1, PITCH).astype("f") - 0.5
    grid = np.stack(np.meshgrid(axes, axes), -1)
    samples = [warp(cv2.GaussianBlur(m, (0, 0), PITCH / 3), grid) for m in moves]
    nodes = project(samples)
    final = np.stack([evaluate(v / Q, XY + 0.5) for v in nodes]).astype("f")
    return nodes, final


def align(group, moves, ctx):
    out = []
    for field in ("rgb", "sdf"):
        out.append(
            np.stack(
                [
                    warp(
                        getattr(s, field)[:, :: -1 if flip else 1].astype("f"),
                        XY + move,
                    )
                    for (s, flip), move in zip(group, moves, strict=True)
                ]
            )
        )
    return (*out, ctx)


def pose(group):
    (_, _, context), maps = register(group, return_maps=True)
    raw = maps - XY
    nodes, moves = constrain(raw)
    aligned = align(group, moves, context)
    signed = np.tanh(aligned[1] / 10)
    confidence = np.exp(-abs(signed - average(signed)))
    state, ctx, ids, row = pool(
        group,
        lambda _: aligned,
        binding=partial(bind, moves=moves, confidence=confidence),
    )
    before, lowest = folding(raw)
    after, floor = folding(moves)
    assert after == 0 and row["min_weight"] > 0
    row.update(
        before=before,
        minimum_before=lowest,
        after=after,
        minimum_after=floor,
        bound=float(bound(nodes / Q).max() / PITCH),
        initial=float(np.linalg.norm(raw, axis=-1).mean()),
        retained=float(np.linalg.norm(moves, axis=-1).mean()),
        change=float(np.linalg.norm(moves - raw, axis=-1).mean()),
    )
    return state, ctx, ids, row, nodes


def term(item):
    cv2.setNumThreads(1)
    word, sources = item

    @lru_cache(maxsize=20)
    def get(uid):
        return view((uid, (word, 0.0)))

    poses = []
    for row in sources:
        group = [
            (get(uid), flip)
            for uid, flip in zip(row["sources"], row["mirror"], strict=True)
        ]
        p = pose(group)
        assert all(p[3][k] == row[k] for k in ("sources", "mirror"))
        poses.append(p)
    return word, poses


def snapshot():
    return {
        str(path): digest(path)
        for path in (PRIOR / "weights.json", FIXED / "base.npz", ROOT / "base.npz")
    }


def run():
    FIXED.mkdir(parents=True, exist_ok=True)
    for phase in ("base", "lessons"):
        name = phase + "-sources.json"
        inputs = json.loads((PRIOR / name).read_bytes())
        words, rows, info = [], [], {}
        with ProcessPoolExecutor(max_workers=3) as workers:
            for w, poses in workers.map(term, sorted(inputs.items())):
                info[w] = [p[3] for p in poses]
                words.extend([w] * len(poses))
                rows.extend(poses)
                if len(info) % 8 == 0:
                    print(phase, len(info), flush=True)
        state, ctx, ids, _, nodes = zip(*rows, strict=True)
        np.savez_compressed(
            FIXED / (phase + ".npz"),
            words=words,
            params=state,
            contexts=ctx,
            bindings=ids,
        )
        np.savez_compressed(ROOT / (phase + ".npz"), words=words, nodes=nodes)
        (FIXED / name).write_text(json.dumps(info, indent=1) + "\n")
        if phase == "base":
            before = snapshot()
    assert before == snapshot()
    (ROOT / "retention.json").write_text(json.dumps(before, indent=1) + "\n")


if __name__ == "__main__":
    run()
