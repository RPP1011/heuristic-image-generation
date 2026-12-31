"""Ablate learned slot groups and test a 160-bit redistribution without refitting."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .bench import cohort, shape
from .capacity import project
from .observe import fields
from .program import WEIGHTS, K, Linear, N, P, Vocabulary, pack, points
from .recognize import SEED, _rank, _score, describe
from .render import view
from .rotate_data import shell

DEST = Path("run/assembly_budget.json")


class Budget:
    def __init__(self, model):
        self.model = model
        m = (model.bank.astype(float) ** 4).sum(2)[np.arange(P), model.index]
        self.mass = (m / m.sum(1, keepdims=True)).mean(0)
        self.mode = np.array(
            [np.bincount(q, minlength=K).argmax() for q in model.index.T]
        )
        order = np.argsort(self.mass, kind="stable")
        self.quiet = order[:8]
        self.busy = order[-8:]
        self.random = np.random.default_rng(913).choice(P, 8, replace=False)
        self.pairs = np.array(np.triu_indices(K)).T
        self.mix = model.bank[self.busy[:, None, None], self.pairs].mean(2)
        self.norm = np.sum(self.mix**2, axis=2)

    def reset(self, q, ids):
        changed = q.copy()
        changed[ids] = self.mode[ids]
        return changed

    def choose_pair(self, f):
        local = f[self.model.cells[self.busy]]
        costs = self.norm - 2 * np.einsum("ijk,ik->ij", self.mix, local)
        return self.pairs[costs.argmin(1)]

    def restore(self, q, extra=None):
        # In the 160-bit variant, read second choices from the quiet positions.
        if extra is None:
            extra = q[self.quiet]
            q = self.reset(q, self.quiet)
        field = self.model.decode(q)
        cells = self.model.cells[self.busy]
        field[cells] = (field[cells] + self.model.bank[self.busy, extra]) * 0.5
        return field

    def variants(self, f, linear):
        q = project(self.model, f)
        options = {
            "full": q,
            "quiet": self.reset(q, self.quiet),
            "busy": self.reset(q, self.busy),
            "random": self.reset(q, self.random),
        }
        codes = {k: pack(v).hex() for k, v in options.items()}
        out = {k: self.model.decode(v) for k, v in options.items()}
        first, extra = self.choose_pair(f).T
        pair = q.copy()
        pair[self.busy] = first
        out["extra"] = self.restore(pair, extra)
        codes["extra"] = (pack(pair) + pack(np.tile(extra, 4))[:5]).hex()
        pair[self.quiet] = extra
        out["swap"] = self.restore(pair)
        codes["swap"] = pack(pair).hex()
        v = project(linear, f)
        out["linear"] = linear.decode(v)
        codes["linear"] = pack(v).hex()
        return codes, out


def orientation(model, f):
    errors = {}
    for name, axis in [("base", None), ("x", (1, 2)), ("y", (2, 0)), ("z", (0, 1))]:
        volume = f if axis is None else np.rot90(f.reshape((N,) * 3), axes=axis).ravel()
        reconstructed = model.decode(project(model, volume))
        errors[name] = float(np.sum((volume - reconstructed) ** 2))
    return errors


def assess(job):
    i, p, original, codes, alternatives, errors = job
    targets = [view(p, j)[1] for j in range(3)]
    signatures = {}
    scores = {}
    for name, f in alternatives.items():
        xyz, _ = points(f)
        masks = [view(xyz, j)[1] for j in range(3)]
        overlap = [
            (a & b).sum() / max(1, (a | b).sum())
            for a, b in zip(masks, targets, strict=True)
        ]
        scores[name] = {
            "iou": float(np.mean(overlap)),
            "distance": shape(p, xyz)["distance"],
            "sse": float(np.sum((original - f) ** 2)),
        }
        signatures[name] = describe(xyz)["geometry"]
    return (
        {"id": i, "codes": codes, "scores": scores, "orientation": errors},
        signatures,
        describe(shell(p))["geometry"],
    )


def summarize(rows):
    idx = np.random.default_rng(913).integers(len(rows), size=(10000, len(rows)))
    out = {}
    for name in rows[0]["scores"]:
        result = {}
        for metric in rows[0]["scores"][name]:
            x = np.array([r["scores"][name][metric] for r in rows])
            y = np.array([r["scores"]["full"][metric] for r in rows])
            gain = (x - y) * (1 if metric in ("iou", "hit") else -1)
            result[metric] = {
                "mean": float(x.mean()),
                "gain": float(gain.mean()),
                "interval": np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
                "wins": int((gain > 0).sum()),
                "worst": float(gain.min()),
                "id": rows[gain.argmin()]["id"],
            }
        out[name] = result
    delta = np.array(
        [r["scores"]["quiet"]["iou"] - r["scores"]["busy"]["iou"] for r in rows]
    )
    orient = {
        k: {
            axis: float(np.mean([r["orientation"][k][axis] for r in rows]))
            for axis in ("base", "x", "y", "z")
        }
        for k in rows[0]["orientation"]
    }
    return {
        "means": out,
        "orientation": orient,
        "quiet_minus_busy": {
            "gain": float(delta.mean()),
            "interval": np.quantile(delta[idx].mean(1), [0.025, 0.975]).tolist(),
        },
    }


def main():
    with np.load(WEIGHTS) as w:
        models = {
            "learned": Vocabulary(w, "learned"),
            "grid": Vocabulary(w, "grid"),
            "linear": Linear(w),
        }
    budget = Budget(models["learned"])
    cases = cohort("test", 640)[512:]
    assert len(cases) == 128

    def jobs():
        for i, p in cases:
            f = fields(p)
            errors = {k: orientation(m, f) for k, m in models.items()}
            yield i, p, f, *budget.variants(f, models["linear"]), errors

    results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in pool.map(assess, jobs()):
            results.append(r)
            if len(results) % 16 == 0:
                print(len(results), flush=True)
    rows, signatures, targets = zip(*results, strict=True)
    perm = np.random.default_rng(SEED).permutation(len(rows))
    for name in signatures[0]:
        order, d = _rank(
            np.stack([s[name] for s in signatures])[perm], np.stack(targets)
        )
        ranks = _score(perm[order], d)["ranks"]
        for rank, row in zip(ranks, rows, strict=True):
            row["scores"][name]["hit"] = int(rank == 1)
    data = {
        "layout": {
            key: getattr(budget, key).tolist()
            for key in ("quiet", "busy", "random", "mass", "mode")
        },
        "summary": summarize(rows),
        "cases": rows,
    }
    DEST.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
    print(data["summary"]["orientation"])
    for k, d in data["summary"]["means"].items():
        print(k, {m: round(v["mean"], 4) for m, v in d.items()})


if __name__ == "__main__":
    main()
