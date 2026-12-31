"""Joint 20-byte shape and recognition program with an explicit bit allocation."""

import json
from pathlib import Path

import numpy as np

from .bench import cohort
from .budget import Budget
from .capacity import project
from .observe import fields
from .program import WEIGHTS, Vocabulary, pack, points, unpack
from .recognize import SEED, _rank, _score, evaluate
from .render import view
from .rotate_data import split

REPORT = Path("run/assembly_memory.json")


def fingerprint(xyz):
    centered = xyz - xyz.mean(0)
    sigma = np.sqrt(np.maximum(np.linalg.eigvalsh(centered.T @ centered / len(xyz)), 0))
    radii = np.quantile(np.linalg.norm(centered, axis=1), [0.25, 0.75])
    return np.rint(np.r_[sigma, radii].clip(0, 1) * 255).astype(np.uint8)


class Memory:
    def __init__(self, model):
        plan = Budget(model)
        self.default = plan.mode
        self.live = np.setdiff1d(np.arange(32), plan.quiet)
        self.model = model

    def write(self, q, xyz):
        q = unpack(pack(q))
        shape = pack(np.r_[q[self.live], np.zeros(8, int)])[:15]
        return shape + fingerprint(xyz).tobytes()

    def read(self, data):
        if len(data) != 20:
            raise ValueError("expected a 20-byte joint program")
        q = self.default.copy()
        q[self.live] = unpack(data[:15] + bytes(5))[:24]
        return q, np.frombuffer(data[15:], np.uint8)


def metrics(a, b):
    gain = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = np.random.default_rng(197).integers(len(gain), size=(10000, len(gain)))
    return {
        "gain": float(gain.mean()),
        "interval": np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
        "wins": int((gain > 0).sum()),
        "losses": int((gain < 0).sum()),
        "worst": float(gain.min()),
    }


def main():
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    memory = Memory(model)
    cases = cohort("test", 768)[640:]
    assert len(cases) == 128
    sources, targets, stored, rows = [], [], [], []
    base, small = [], []
    for i, p in cases:
        t = split(i, p)
        q = project(model, fields(t.a))
        code = memory.write(q, t.a)
        reduced, key = memory.read(code)
        sources.append(t.a)
        targets.append(t.b)
        stored.append(key)
        row = {"id": i, "base": pack(q).hex(), "joint": code.hex()}
        ref = [view(p[t.reference_ids], j)[1] for j in range(3)]
        for name, gallery, choices in (("full", base, q), ("short", small, reduced)):
            xyz = points(model.decode(choices))[0]
            gallery.append(xyz[::4])
            fg = [view(xyz, j)[1] for j in range(3)]
            row[name] = float(
                np.mean(
                    [
                        (a & b).sum() / max(1, (a | b).sum())
                        for a, b in zip(ref, fg, strict=True)
                    ]
                )
            )
        rows.append(row)
        if len(rows) % 16 == 0:
            print(len(rows), flush=True)
    methods = {
        name: evaluate(g, targets)["methods"]["geometry"]
        for name, g in (("raw", sources), ("full", base), ("short", small))
    }
    perm = np.random.default_rng(SEED).permutation(len(rows))
    ranked, d = _rank(
        np.stack(stored)[perm], np.stack([fingerprint(t) for t in targets])
    )
    methods["joint"] = _score(perm[ranked], d)
    ious = {name: [r[name] for r in rows] for name in ("full", "short")}
    top = {k: np.array(m["ranks"]) == 1 for k, m in methods.items()}
    result = {
        "top1": {k: v["top1"] for k, v in methods.items()},
        "silhouette": {k: float(np.mean(v)) for k, v in ious.items()},
        "change": metrics(ious["short"], ious["full"]),
        "identity": metrics(top["joint"], top["full"]),
    }
    print(result)
    REPORT.write_text(
        json.dumps(
            {"summary": result, "methods": methods, "rows": rows},
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
