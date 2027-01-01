"""Estimate edge directions from automatic figure landmarks and exploratory car marks.

The person seeds came from the previous automatic archive. The car anchors
are fresh visual estimates. Both fits draw background samples from the same
unaltered development inventory. COCO annotations are not training inputs.
"""

import argparse
import json
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .generalize_study import image, splits
from .profile_shape import HERE, field
from .traffic_votes import config, scan


def standing_seeds(archive, dev):
    """Rebuild the foot position and stature labels from an earlier automatic run."""
    seeds = {}
    with ZipFile(archive) as z:
        for i in sorted(dev):
            parts = json.loads(z.read(f"{i}/latent.json"))["structure"].get(
                "pieces", []
            )
            rules = json.loads(z.read(f"{i}/rules.json"))
            polygons = [np.asarray(r["polygon"]) for r in rules["pieces"]]
            for j, part in enumerate(parts):
                if part.get("role") != "person":
                    continue
                children = [
                    (p.get("role"), q)
                    for p, q in zip(parts, polygons, strict=True)
                    if p.get("parent") == j
                ]
                heads = [q for role, q in children if role == "person_head"]
                legs = [q for role, q in children if role == "leg"]
                if not heads or not legs:
                    continue
                points = np.vstack([polygons[j], *heads, *legs])
                left, top = points.min(0)
                right, base = points.max(0)
                height = base - top
                d = np.ptp(heads[0][:, 0])
                if (
                    d <= 0
                    or height <= 20
                    or not 5.1 <= height / d <= 9
                    or height > rules["size"][1] * 0.95
                ):
                    continue
                x = heads[0].mean(0)[0]
                seeds.setdefault(i, []).append(
                    [0.5 * x + 0.25 * (left + right), base, height]
                )
    return seeds


def direct(gray, role, x, y, size):
    h, w, k, b = config[role]
    xx, yy = np.meshgrid(
        (np.arange(-4, 2 * w + 4) / 2 - (w - 1) / 2),
        (np.arange(-4, 2 * h + 4) / 2 - (h - b)),
    )
    u = (x + xx * size / k).astype("f")
    v = (y + yy * size / k).astype("f")
    a = cv2.remap(gray, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    hot = field(a)[2:-2, 2:-2]
    hot[
        ((u < 0) | (v < 0) | (u >= gray.shape[1]) | (v >= len(gray)))[4:-4:2, 4:-4:2]
    ] = 0
    return hot


def pair(values):
    a = np.stack(values)
    b = a[:, :, ::-1, :][:, :, :, [0, 5, 4, 3, 2, 1, 6, 7]]
    b[:, :, :, 6] *= -1
    return np.concatenate([a, b]).reshape(len(a) * 2, -1)


def solve(pos, neg):
    x, y = pair(pos), pair(neg)
    cov = np.cov(y, rowvar=False) + 0.45 * np.cov(x, rowvar=False)
    diff = x.mean(0) - y.mean(0)
    a = np.linalg.solve(cov + np.eye(len(diff)) * 0.065, diff)
    return (a / np.linalg.norm(a)).astype("f").reshape(pos[0].shape)


def train(images, dev, marks):
    rng = np.random.default_rng(6441)
    pos = {}
    neg = {}
    w = {}
    current = {}
    for role, items in marks.items():
        pos[role] = [
            direct(images[i], role, x + dx * s, y + dy * s, s * sc)
            for i, v in items.items()
            for x, y, s in v
            for dx, dy, sc in [
                (0, 0, 1),
                (0.03, 0, 1.08),
                (-0.03, 0, 1.08),
                (0, 0.035, 1.0),
                (0, -0.035, 0.93),
            ]
        ]
        neg[role] = []
        for i in sorted(dev):
            if i in items:
                continue
            h, ww = images[i].shape
            for _ in range(2):
                d = rng.uniform(14, min(h, ww) * 0.88)
                neg[role].append(
                    direct(
                        images[i],
                        role,
                        rng.uniform(0.21, 0.79) * ww,
                        rng.uniform(0.45, 0.94) * h,
                        d,
                    )
                )
        current[role] = solve(pos[role], neg[role])
        print(role, len(pos[role]), len(neg[role]), flush=True)

    for epoch in range(3):
        t = time.time()
        hits = {k: [] for k in marks}
        miss = {k: [] for k in marks}
        sub = (
            set(rng.choice(sorted(dev), 500, replace=False).tolist())
            | set(marks["car"])
            | set(marks["person"])
        )
        for i in sorted(sub):
            for role, items in scan(images[i], current, limit=5).items():
                for value, x, y, s, f in items:
                    if any(
                        abs(x - u) < s * (0.14 if role == "car" else 0.085)
                        and abs(y - v) < s * 0.13
                        and 0.72 < r / s < 1.36
                        for u, v, r in marks[role].get(i, [])
                    ):
                        hits[role].append(f)
                    elif i not in marks[role] and (role != "person" or value < 3.7):
                        miss[role].append(f)
        for role in marks:
            neg[role] += miss[role]
            w[role] = solve(pos[role] + hits[role] * 2, neg[role])
            print(
                epoch,
                role,
                len(hits[role]),
                len(miss[role]),
                round(time.time() - t, 2),
                flush=True,
            )
        current = {role: w[role] + current[role] * 0.25 for role in marks}

    return current


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--automatic",
        type=Path,
        help="derive upright examples from an earlier automatic.zip",
    )
    args = cli.parse_args()
    cv2.setNumThreads(1)
    groups, small = splits()
    dev = set(groups["development"]) | set(groups["reserved"])
    dev -= set(small)
    marks = {
        key: {int(i): v for i, v in table.items()}
        for key, table in json.loads(
            (HERE / "traffic_landmarks.json").read_bytes()
        ).items()
    }
    if args.automatic:
        marks["person"] = standing_seeds(args.automatic, dev)
    assert all(set(v) <= dev for v in marks.values())
    images = {i: cv2.cvtColor(image(i, False), cv2.COLOR_RGB2GRAY) for i in dev}
    table = train(images, dev, marks)
    args.output.write_text(
        json.dumps(
            {
                "units": 4096,
                "votes": np.rint(4096 * table["person"]).astype(int).tolist(),
            },
            separators=(",", ":"),
        )
        + "\n"
    )
