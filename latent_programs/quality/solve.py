"""Small quantized ridge filters. Python standard library only."""

import json
import sys


def solve(gram):
    # Eliminate the zero center column and preserve the central level by
    # making the fitted correction sum to zero after quantization.
    active = [i for i in range(25) if i != 12]
    rows = [[float(gram[i][j]) for j in active + [25]] for i in active]
    ridge = max(1, sum(r[i] for i, r in enumerate(rows)) * 0.0004)
    for i, r in enumerate(rows):
        r[i] += ridge
    for i, r in enumerate(rows):
        scale = r[i]
        r[:] = [x / scale for x in r]
        for j, s in enumerate(rows):
            if i != j:
                factor = s[i]
                s[:] = [x - factor * y for x, y in zip(s, r, strict=True)]
    taps = [round(4096 * r[-1]) for r in rows]
    taps.insert(12, -sum(taps))
    if sum(map(abs, taps)) > 65536:
        raise ValueError("ill-conditioned filter")
    return taps


def fit(data):
    return {"taps": [[solve(g) for g in group] for group in data["gram"]]}


if __name__ == "__main__":
    print(json.dumps(fit(json.load(sys.stdin)), separators=(",", ":")))
