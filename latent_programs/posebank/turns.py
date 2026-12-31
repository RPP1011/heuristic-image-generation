"""Conservative post-hoc screen for changes in relative direction after contact binding."""

import json
from itertools import combinations

import numpy as np

from .novelty import points
from .pack import CACHE, OUT


def eligible(path):
    # A long path with a distinguishable direction, even when reversed.
    p = path - path.mean()
    x, y = np.linalg.svd(np.column_stack([p.real, p.imag]), compute_uv=False)
    return x / np.sqrt(len(p)) >= 10 and x >= 1.5 * y


def turn(path, goal):
    p = path - path.mean()
    g = goal - goal.mean()
    gain = np.vdot(p, g) / max(1e-9, np.vdot(p, p).real)
    deviation = np.linalg.norm(g - p * gain) / max(1e-9, np.linalg.norm(g))
    return np.angle(gain, deg=True), deviation


def pair_turn(a, b):
    return abs((a - b + 90) % 180 - 90)


def assess(poses, records):
    base, a, b = [points(poses[i]) for i in (0, 1, 3)]
    data = []
    for i, j in combinations(range(len(base)), 2):
        if not all(eligible(base[k]) for k in [i, j]):
            continue
        support = [r for r in records if r and r[i] is not None and r[j] is not None]
        if len(support) < 8:
            continue
        angles = []
        errors = []
        for variant in (a, b):
            x, e = turn(base[i], variant[i])
            y, f = turn(base[j], variant[j])
            angles.append(float((x - y + 90) % 180 - 90))
            errors.extend([e, f])
        delta = pair_turn(*angles)
        if max(errors) > 0.2 or delta < 20:
            continue
        data.append(
            {
                "pair": [i, j],
                "jointly_seen": len(support),
                "degrees": round(delta, 2),
                "signed": np.round(angles, 2).tolist(),
                "max_residual": round(float(max(errors)), 4),
            }
        )
    return data


def main():
    joint = json.loads((OUT / "joint.json").read_text())
    programs = json.loads((CACHE / "expanded.json").read_text())
    motions = json.loads((CACHE / "motions.json").read_text())
    subset = joint["blind"]["both_strict"]
    result = {w: assess(programs[w], motions[w]["observed"]) for w in subset}
    print(len(subset), "words pass both naming and novelty")
    examples = [(w, max(r, key=lambda v: v["degrees"])) for w, r in result.items() if r]
    print(len(examples), "with relative turns")
    for row in examples:
        print(row)
    (OUT / "turns.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
