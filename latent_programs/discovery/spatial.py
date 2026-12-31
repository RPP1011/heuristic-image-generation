"""Fit directional distributions of utterances using only observed pointing."""

import json
import math
import sys


def fit(rows):
    result = {}
    for word, events in rows.items():
        # Robust first and second moments of direction and distance.
        vectors = []
        for x, y, dx, dy in events:
            u, v = x - 15.5 + 0.65 * dx, y - 15.5 + 0.65 * dy
            r = math.hypot(u, v)
            if r > 2:
                vectors.append([u / r, v / r, min(30, r)])
        if len(vectors) < 10:
            continue
        mx, my, mr = [sum(z) / len(vectors) for z in zip(*vectors)]
        strength = math.hypot(mx, my)
        if not strength:
            continue
        angle = math.atan2(my, mx)
        axial = sum(
            (x * math.cos(angle) + y * math.sin(angle)) ** 2 for x, y, _ in vectors
        ) / len(vectors)
        vals = [
            round(math.degrees(angle)),
            round(1000 * strength),
            round(mr * 16),
            round(axial * 1000),
            len(vectors),
        ]
        result[word] = vals
    return result


if __name__ == "__main__":
    print(json.dumps(fit(json.load(sys.stdin)), separators=(",", ":"), sort_keys=True))
