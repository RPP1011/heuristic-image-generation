"""A single-grid planner with separately switchable and explainable evidence."""

import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from codec import rgb
from continuum.generate import Canvas
from continuum.grid import FEATURES, features, leaves, reduce
from planning import grammar, intent, roles
from planning.data import split_ids
from planning.evaluate import SOURCES, load
from program import features as context_features


def path(tree, values):
    node = 0
    conditions = []
    while tree["left"][node] != -1:
        f = tree["feature"][node]
        t = tree["threshold"][node]
        hit = values[f] <= t
        conditions.append(
            f"{FEATURES[f]} {values[f]:.4g} {'≤' if hit else '>'} {t:.4g}"
        )
        node = tree["left" if hit else "right"][node]
    return conditions


def repeat(grid, b):
    return np.broadcast_to(grid, (b, *grid.shape))


def detail(fine, colors, draws):
    # Use one random number per output cell. A changed context elsewhere must not
    # silently reassign the random numbers to different physical locations.
    ctx = context_features(rgb(colors[None]))[0][0]
    atoms = np.zeros_like(ctx)
    for k in np.unique(ctx):
        scores = fine[k].ravel().astype(float)
        if not scores.sum():
            scores = fine.sum(0).ravel().astype(float)
        mask = ctx == k
        atoms[mask] = np.searchsorted(
            np.cumsum(scores) / scores.sum(), draws[mask], side="right"
        )
    return atoms


class Planner(Canvas):
    def __init__(self):
        super().__init__()
        self.w = load()
        self.levels = json.loads(Path("run/plan_eval.json").read_text())["levels"]

    def generate(
        self,
        text,
        seed=0,
        *,
        layout=None,
        variant="all",
        mute=(),
        force=None,
        inspect=False,
        couple_to=None,
    ):
        if couple_to is not None and (inspect or force):
            raise ValueError(
                "coupled draws use separate uniforms and cannot be forced or traced as ordinary samples"
            )
        rng = np.random.default_rng(seed)
        distribution, _ = self.prior.distribution(text)
        sampled = int(rng.choice(len(distribution), p=distribution))
        if layout is None:
            layout = sampled
        if not 0 <= layout < len(distribution):
            raise ValueError("layout out of range")
        colors = self.prior.layouts[layout].astype("f") * (31 / 255)
        root = split_ids(colors[None], reduce(colors[None]), self.trees[8]["centers"])[
            0
        ]
        known = {4: root.astype(np.int16)}
        coeff = {}
        reports = {}
        doc = intent.plan(self.w["intent"], [text])
        for n in (8, 16):
            tree = self.trees[n]
            weights = np.array(self.levels[str(n)]["weights"][variant], dtype=float)
            for name in mute:
                weights[SOURCES.index(name)] = 0
            coeff[str(n)] = weights.tolist()
            known[n] = np.full((n, n), -1, np.int16)
            fine = np.zeros((2 * n, 2 * n, 3), np.float32)
            reports[n] = [None] * (n * n)
            for diagonal in range(2 * n - 1):
                y = np.arange(max(0, diagonal - n + 1), min(diagonal + 1, n))
                x = diagonal - y
                b = len(y)
                z = features(repeat(colors, b), repeat(fine, b), y, x)
                layer = leaves(tree, z)
                base = np.log(tree["p"][layer])
                batch = {k: repeat(v, b) for k, v in known.items()}
                g, parents = grammar.vote(self.w["grammar"], n, batch, y, x)
                r, neighbors = roles.vote(self.w["roles"], n, batch, y, x)
                prepared = {n: tuple(repeat(arr[0], b) for arr in doc[n])}
                t = intent.vote(self.w["intent"], n, prepared, y, x)
                logits = np.stack([base, g, r, t], axis=2) * weights
                p = softmax(logits.sum(2), axis=1)
                draws = rng.random(b)
                ids = (draws[:, None] > p.cumsum(1)).sum(1).clip(max=127)
                if couple_to is not None:
                    ids = couple_to(n, y, x, p)
                for j, (v, u) in enumerate(zip(y, x, strict=True)):
                    key = (n, int(v), int(u))
                    if force and key in force:
                        idx = force[key]
                        if not isinstance(idx, (int, np.integer)) or not 0 <= idx < 128:
                            raise ValueError("choose a split in 0..127")
                        ids[j] = idx
                    if inspect:
                        reports[n][v * n + u] = {
                            "values": z[j].tolist(),
                            "leaf": int(layer[j]),
                            "parent": int(parents[j]),
                            "context": int(neighbors[j]),
                            "draw": float(draws[j]),
                            "logits": logits[j],
                            "prob": p[j],
                            "forced": bool(force and key in force),
                        }
                known[n][y, x] = ids
                values = colors[y, x, None, :] + tree["centers"][ids].reshape(-1, 4, 3)
                for j in range(4):
                    fine[2 * y + j // 2, 2 * x + j % 2] = values[:, j].clip(0, 31)
            colors = fine
        if force and any(
            n not in (8, 16) or not (0 <= y < n and 0 <= x < n) for n, y, x in force
        ):
            raise ValueError("invalid split location")
        base = np.rint(colors).clip(0, 31).astype(np.uint8)
        atoms = detail(self.prior.fine, base, rng.random((32, 32)))
        program = {
            "text": text,
            "seed": int(seed),
            "layout": int(layout),
            "layout_probability": float(distribution[layout]),
            "variant": variant,
            "muted": list(mute),
            "weights": coeff,
            "root": root.tolist(),
            "splits": {str(n): known[n].tolist() for n in (8, 16)},
            "atoms": atoms.tolist(),
            "forced": [
                [int(n), int(y), int(x), int(k)]
                for (n, y, x), k in (force or {}).items()
            ],
        }
        if couple_to is not None:
            program["coupled"] = True
        grid = np.dstack([base, atoms % 256, atoms // 256]).astype("u1")
        np.testing.assert_array_equal(grid, self.replay(program))
        return grid, program, reports if inspect else None

    def explain(self, program, reports, n, y, x):
        """Account for every nat of log odds against the strongest other candidate."""
        if n not in (8, 16) or not (0 <= y < n and 0 <= x < n):
            raise ValueError("invalid split location")
        obs = reports[n][y * n + x]
        split = program["splits"][str(n)][y][x]
        p = obs["prob"]
        runner = next(int(i) for i in np.argsort(-p) if i != split)
        scores = obs["logits"][split] - obs["logits"][runner]

        def evidence(k):
            return {
                "id": k,
                "p": float(p[k]),
                "deltas": self.trees[n]["centers"][k].reshape(4, 3).tolist(),
                "grammar": grammar.explain(self.w["grammar"], n, obs["parent"], k),
                "roles": roles.explain(self.w["roles"], n, obs["context"], k),
                "intent": intent.explain(self.w["intent"], n, program["text"], y, x, k),
            }

        cumulative = p.cumsum()
        return {
            "level": n,
            "row": y,
            "col": x,
            "draw": obs["draw"],
            "forced": obs["forced"],
            "interval": [
                float(cumulative[split - 1]) if split else 0.0,
                float(cumulative[split]),
            ],
            "leaf": obs["leaf"],
            "path": path(self.trees[n], obs["values"]),
            "choice": evidence(split),
            "alternative": evidence(runner),
            "scores": dict(zip(SOURCES, scores.tolist(), strict=True)),
            "log_odds": float(np.log(p[split] / p[runner])),
        }
