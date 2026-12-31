"""Fit two surface brightness coefficients and one homogeneous control."""

import json
import sys


def fit(m):
    a, b, c = m[0][0] + 0.002, m[0][1], m[1][1] + 0.002
    r, s = m[0][3], m[1][3]
    det = a * c - b * b

    def q(v):
        return max(-4096, min(4096, round(4096 * v)))

    return {
        "surface": [q((r * c - s * b) / det), q((s * a - r * b) / det)],
        "constant": q(m[2][3]),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            fit(json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)),
            separators=(",", ":"),
        )
    )
