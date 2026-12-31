"""Development-only stress test of articulated silhouette connectivity."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from articulation.kinematics import LIMBS, rotate
from articulation.model import RigModel
from articulation.skin import deform


def connected(mask, points):
    """All three joints hit the same 8-connected island within two native pixels."""
    components, _ = label(mask, np.ones((3, 3)))
    common = None
    for x, y in points:
        i, j = int(x), int(y)
        left, top = max(0, i - 2), max(0, j - 2)
        if i + 3 <= left or j + 3 <= top:
            return False
        patch = components[top : j + 3, left : i + 3]
        v, u = np.mgrid[: patch.shape[0], : patch.shape[1]]
        inside = (u + left + 0.5 - x) ** 2 + (v + top + 0.5 - y) ** 2 <= 4
        ids = set(patch[inside]) - {0}
        common = ids if common is None else common & ids
        if not common:
            return False
    return True


def audit(m):
    report = {
        "actors": len(m.actors),
        "chains": len(m.actors) * 4,
        "visible": 0,
        "supported": 0,
        "eligible": 0,
        "no_op": 0,
        "max_length_error": 0,
        "trials": 0,
        "rigid_only": 0,
        "blended_only": 0,
        "both": 0,
        "neither": 0,
        "failures": [],
    }
    for key in sorted(m.actors):
        source, owner = m.source(key), m.ownership(key)
        rgba = m.decode_layer(
            {"annotation": "actor-" + key, "color": None, "flip": False}
        )
        identity, origin = deform(rgba, owner, source, source)
        report["no_op"] += int(
            origin == (0, 0) and identity.tobytes() == rgba.tobytes()
        )
        for chain in LIMBS:
            part = source[list(chain)]
            if min(part[:, 2]) < 2:
                continue
            report["visible"] += 1
            lengths = np.linalg.norm(np.diff(part[:, :2], axis=0), axis=1)
            if min(lengths) < 4 or any((owner == j).sum() < 8 for j in chain[1:]):
                continue
            report["supported"] += 1
            if not connected(owner >= 0, part[:, :2]):
                continue
            report["eligible"] += 1
            for pivot in chain[:2]:
                for angle in [-45, 45]:
                    target = rotate(source, pivot, angle)
                    pts = target[list(chain), :2]
                    err = abs(lengths - np.linalg.norm(np.diff(pts, axis=0), axis=1))
                    report["max_length_error"] = max(
                        report["max_length_error"], float(max(err))
                    )
                    results = []
                    for smooth in (False, True):
                        image, offset = deform(rgba, owner, source, target, smooth)
                        results.append(
                            connected(np.asarray(image)[:, :, 3] >= 128, pts - offset)
                        )
                    report["trials"] += 1
                    case = ["neither", "rigid_only", "blended_only", "both"][
                        results[0] + 2 * results[1]
                    ]
                    report[case] += 1
                    if case != "both":
                        report["failures"].append([key, pivot, angle, case])
    return report


if __name__ == "__main__":
    report = audit(RigModel())
    Path("run/articulation.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "failures"})
