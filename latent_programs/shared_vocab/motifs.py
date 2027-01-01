"""Compile the experimental bank and match its polygons in unclaimed regions."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .catalog import DEFAULT, ROOT, compact
from .grounding import fingerprint
from .mining import SIDE, feature, grid_feature, lattices, responses, runs, template
from .residual import reverse_map, verify_photo
from .structure import snap

BANK = ROOT / "run/shared_vocab/motifs.json"


def extend(base, bank):
    data = deepcopy(base)
    data.pop("version")
    for entry in bank:
        name = entry["name"]
        if name in data["concepts"]:
            raise ValueError("Conflicting name " + name)
        word = name.replace("_", " ")
        aliases = [word] if word.endswith("s") else [word, word + "s"]
        data["concepts"][name] = {
            "aliases": aliases,
            "variants": {
                "motif": {
                    "source": "Residual recurrence study",
                    "unit": entry["polygons"],
                    "grid": entry["grid"],
                }
            },
        }
    data["version"] = sha256(compact(data).encode()).hexdigest()[:16]
    return data


def bounds(run, grid):
    _, axis, x, y, p = run
    box = [x, y, x + (3 if grid else 4) * p, y + (3 if grid else 1) * p]
    return [box[1], box[0], box[3], box[2]] if axis else box


def placement(run, grid, phase, source):
    # The outer cells allow phase to slide continuously within the observed
    # support. Decode only the inner two-by-two or three-by-one complete cells.
    _, axis, x, y, p = run
    cx = x + ((1 if grid else 1.5) + (phase % SIDE) / SIDE) * p
    cy = y + ((1 + (phase // SIDE) / SIDE) if grid else 0.5) * p
    if axis:
        cx, cy = cy, cx
    l, t, r, b = source["content_box"]
    u, v, w, h = source["scene_viewport"]
    size = (2 if grid else 3) * p * max(w / (r - l), h / (b - t))
    return {
        "position": [
            snap(u + (cx - l) * w / (r - l)),
            snap(v + (cy - t) * h / (b - t)),
        ],
        "size": max(4, snap(size)),
        "turn_deg": 90 if axis else 0,
        "mirror": bool(axis) != (not grid and phase >= SIDE),
    }


def scan_frame(rgb, source):
    """Bound temporary work for large images. Never resample claimed pixels into a candidate."""
    verify_photo(rgb, source)
    w, h = source["size"]
    if max(w, h) <= 160:
        return rgb, source, np.ones(2)
    dims = tuple(max(1, round(d * 160 / max(w, h))) for d in (w, h))
    mask = reverse_map(source)
    clean = rgb.copy()
    clean[~mask] = 0
    small = cv2.resize(clean, dims, interpolation=cv2.INTER_AREA)
    valid = cv2.resize(mask.astype("f"), dims, interpolation=cv2.INTER_AREA) > 0.99999
    return (
        small,
        {
            "size": list(dims),
            "rgb_sha256": sha256(small.tobytes()).hexdigest(),
            "valid": valid,
        },
        np.divide([w, h], dims),
    )


def attach(rgb, latent, source, concepts):
    """Opt-in, after the ordinary matcher. Unknowns stay unknown below threshold."""
    small, scan, scale = scan_frame(rgb, source)
    candidates = []
    for grid in (False, True):
        bank = {
            k: c["variants"]["motif"]
            for k, c in concepts.items()
            if "motif" in c["variants"] and c["variants"]["motif"]["grid"] == grid
        }
        if not bank:
            continue
        profiles = [template(row["unit"]) for row in bank.values()]
        for run in (lattices if grid else runs)(small, scan):
            patch = (grid_feature if grid else feature)(small, run)
            scores, phase = responses(patch[None], profiles, grid)
            index = int(scores[0].argmax())
            score = float(scores[0, index])
            if score < 0.59:
                continue
            name = list(bank)[index]
            # Convert the measurement and phase back to the original source coordinates.
            _, axis, x, y, p = run
            sx, sy = scale[::-1] if axis else scale
            scaled = [run[0], axis, x * sx, y * sy, p * sx]
            row = {
                "concept": name,
                "variant": "motif",
                **placement(scaled, grid, int(phase[0, index]), source),
            }
            x, y, r, b = np.array(bounds(run, grid)) * np.tile(scale, 2)
            box = [int(x), int(y), int(np.ceil(r)), int(np.ceil(b))]
            evidence = {
                "method": "residual lattice" if grid else "residual run",
                "box": box,
                "agreement": round(score, 4),
                "recurrence": round(run[0], 4),
            }
            candidates.append((float(score * run[0]), row, evidence))
    free = reverse_map(source)
    count = len(latent["instances"])
    for _, row, evidence in sorted(candidates, key=lambda c: -c[0]):
        i = len(latent["instances"])
        if i >= 16 or i - count >= 3:
            break
        x, y, r, b = evidence["box"]
        if not free[y:b, x:r].all():
            continue
        free[y:b, x:r] = False
        source["measurements"][f"/instances/{i}"] = evidence
        latent["instances"].append(row)
    source["latent_sha256"] = fingerprint(latent)
    return len(latent["instances"]) - count


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--bank", type=Path, default=BANK)
    args = cli.parse_args()
    expanded = extend(
        json.loads(DEFAULT.read_bytes()), json.loads(args.bank.read_bytes())
    )
    with args.out.open("x") as dest:
        dest.write(compact(expanded) + "\n")
    print(expanded["version"])
