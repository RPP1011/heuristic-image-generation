"""A tiny language of functions from observed family bindings to probability rules.

Rows are indexed by (A, B, C) in reading order with D (bottom right) hidden.
Expressions have no access to photos, image IDs or D at inference.
"""

import json
from pathlib import Path

import numpy as np

FAMILIES = 16
KEYS = np.indices((16, 16, 16)).reshape(3, -1).T
LEAVES = ("prior", "A", "B", "C", "AB", "AC", "BC")
OPS = ("average", "consensus", "join", "contrast")
SCALES = (1, 2, 4)


def partitions():
    # Block the same three-input contexts across scales, before computing marginals.
    order = np.random.default_rng(1047).permutation(len(KEYS))
    return order[1792:], order[1024:1792], order[:1024]


def normalize(p):
    return p / p.sum(axis=-1, keepdims=True)


def learn_leaves(table, visible):
    """Summarize only permitted rows. No leaf sees all three inputs."""
    counts = table.reshape(-1, 16)[visible]
    values = {"prior": normalize(counts.sum(0, dtype=float) + 1)[None]}
    for name in LEAVES[1:]:
        index = binding(KEYS[visible], name)
        total = np.zeros((16 ** len(name), 16))
        np.add.at(total, index, counts)
        values[name] = normalize(total + 32 * values["prior"])
    return values


def binding(keys, name):
    if name == "prior":
        return np.zeros(len(keys), int)
    result = np.zeros(len(keys), int)
    for c in name:
        result = result * 16 + keys[:, "ABC".index(c)]
    return result


def terminals(leaves, keys):
    return {s: leaves[s][binding(keys, s)] for s in LEAVES}


def apply(op, left, right, base):
    if op == "average":
        return 0.5 * (left + right)
    if op == "consensus":
        return normalize(np.sqrt(left * right))
    if op == "join":
        # Combine two votes, removing one copy of shared evidence.
        return normalize(left * right / base)
    if op == "contrast":
        # Amplify features favored by the left vote relative to the right.
        return normalize(left * np.sqrt(left / right))
    raise ValueError(op)


def scope(tree):
    if isinstance(tree, str):
        return set() if tree == "prior" else set(tree)
    return scope(tree[1]) | scope(tree[2])


def correction(left, right):
    shared = "".join(sorted(scope(left) & scope(right)))
    return shared if shared in LEAVES else "prior"


def expand(tree, leaves, keys, trace=None):
    """Recursively ground a program. An optional trace exposes all child rules."""
    table = terminals(leaves, keys)

    def walk(t):
        if isinstance(t, str):
            value = table[t]
        else:
            op, left, right = t
            value = apply(op, walk(left), walk(right), table[correction(left, right)])
        if trace is not None:
            trace.append((pretty(t), value))
        return value

    return walk(tree)


def pretty(tree):
    if isinstance(tree, str):
        return tree
    op, a, b = tree
    return f"{op}({pretty(a)}, {pretty(b)})"


def generate(tree, leaves, **fixed):
    """Specialize the generator with zero or more bindings and emit concrete rules."""
    mask = np.ones(len(KEYS), bool)
    for name, value in fixed.items():
        if (
            name not in ("A", "B", "C")
            or not isinstance(value, (int, np.integer))
            or not 0 <= value < 16
        ):
            raise ValueError("Use A, B or C with a family from 0 to 15")
        mask &= KEYS[:, "ABC".index(name)] == value
    keys = KEYS[mask]
    probabilities = expand(tree, leaves, keys)
    for key, p in zip(keys, probabilities, strict=True):
        yield tuple(map(int, key)), p


class Generator:
    """Ground the selected expression on one scale using only non-hidden counts."""

    def __init__(self, radius=1, depth=None, folder=None):
        root = Path(folder) if folder else Path(__file__).resolve().parent / "run"
        if radius not in SCALES:
            raise ValueError("Spacing must be 1, 2 or 4")
        self.radius = radius
        report = json.loads((root / "generator.json").read_text())
        self.tree = (
            report["tree"] if depth is None else report["history"][depth]["tree"]
        )
        with np.load(root / "generator.npz") as archive:
            self.leaves = {name: archive[f"r{radius}_{name}"] for name in LEAVES}
        with np.load(root / "groups.npz") as archive:
            self.centers = archive["centers"]
            self.group = archive["group"]
        self.hidden = set(partitions()[2].tolist())

    def emit(self, **fixed):
        return generate(self.tree, self.leaves, **fixed)

    def explain(self, a, b, c):
        keys = np.array([[a, b, c]])
        if not np.issubdtype(keys.dtype, np.integer) or np.any(
            (keys < 0) | (keys > 15)
        ):
            raise ValueError("Expected three family IDs from 0 to 15")
        trace = []
        p = expand(self.tree, self.leaves, keys, trace)[0]
        return {
            "context": [int(a), int(b), int(c)],
            "masked": (256 * int(a) + 16 * int(b) + int(c)) in self.hidden,
            "prediction": int(p.argmax()),
            "distribution": p.tolist(),
            "trace": [
                {
                    "expression": t,
                    "top": int(v[0].argmax()),
                    "probability": float(v[0].max()),
                }
                for t, v in trace
            ],
        }

    def complete(self, code, row, col):
        """Replace only D's pattern by the predicted family's representative."""
        r = self.radius
        if not (0 <= row < 32 - r and 0 <= col < 32 - r and row & r == col & r == 0):
            raise ValueError("Choose the top-left cell of an aligned group")
        triple = code[[row, row, row + r], [col, col + r, col]]
        if (triple[:, 4] == 0).any():
            raise ValueError("All three context cells must be active")
        result = self.explain(*self.group[triple[:, 3]])
        out = code.copy()
        out[row + r, col + r, 3] = self.centers[result["prediction"]]
        return out, result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Emit visual rules with optional fixed family IDs."
    )
    for name in "ABC":
        parser.add_argument("--" + name, type=int, choices=range(16))
    parser.add_argument("--radius", type=int, choices=SCALES, default=1)
    parser.add_argument("--depth", type=int, choices=range(5))
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    g = Generator(args.radius, args.depth)
    bound = {
        k: v for k, v in vars(args).items() if k in ("A", "B", "C") and v is not None
    }
    for key, p in g.emit(**bound):
        row = (
            g.explain(*key)
            if args.trace
            else {
                "context": key,
                "prediction": int(p.argmax()),
                "distribution": p.tolist(),
            }
        )
        print(json.dumps(row))
