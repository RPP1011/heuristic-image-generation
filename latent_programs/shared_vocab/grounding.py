"""Trace accepted measurements to the oriented RGB input, outside the decoder."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .residual import coverage


def fingerprint(z):
    return sha256(json.dumps(z, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_map(rgb, crop, observed, offset, trace, latent):
    """Coordinates here are continuous pixel edges, before quantization or edits."""
    h, w = observed.shape[:2]
    x, y, r, b = crop
    scale = np.array([(r - x) / w, (b - y) / h])

    def project(points):
        p = np.asarray(points, float).reshape(-1, 2)
        return (np.clip(p, 0, [w, h]) * scale + [x, y]).round(4).ravel().tolist()

    result = {}
    for path, measurement in trace.items():
        record = dict(measurement)
        if "box" in record:
            record["box"] = project(record["box"])
        for key in ("segments", "bands"):
            if key in record:
                record[key] = [project(line) for line in record[key]]
        result[path] = record
    return {
        "units": "EXIF-oriented input pixel edges, top left origin, xyxy",
        "size": [rgb.shape[1], rgb.shape[0]],
        "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
        "content_box": crop,
        "scene_viewport": [*offset.tolist(), w, h],
        "latent_sha256": fingerprint(latent),
        "measurements": result,
    }


def check_source(source, latent):
    if source["latent_sha256"] != fingerprint(latent):
        raise ValueError("Source map belongs to a different latent or an earlier edit")


def pointer(row):
    # The compiler emits only fixed field names and zero-based indices.
    return "/" + "/".join(map(str, row["path"]))


def bind_source(source, latent, entities):
    """Refresh names and renderer roots. Never relocate observations after an edit."""
    measurements = source["measurements"]
    if len(measurements) != len(entities) or set(measurements) != {
        pointer(row) for row in entities
    }:
        raise ValueError("Source measurements and latent entities differ")
    header = {k: v for k, v in source.items() if k != "measurements"}
    return {
        **header,
        "coverage": coverage(source),
        "latent_sha256": fingerprint(latent),
        "entities": [
            {**row, "evidence": measurements[pointer(row)]} for row in entities
        ],
    }


def read_source(path, latent):
    path = Path(path)
    file = path.with_name("source.json")
    if path.name != "latent.json" or not file.exists():
        return None
    data = json.loads(file.read_bytes())
    check_source(data, latent)
    data["measurements"] = {
        pointer(row): row["evidence"] for row in data.pop("entities")
    }
    return data


def locate(path, lib, selector=None):
    latent = json.loads(Path(path).read_bytes())
    source = read_source(path, latent)
    if source is None:
        raise ValueError("Need an image encoding with source.json beside latent.json")
    rows = lib.describe(latent)["entities"]
    bound = bind_source(source, latent, rows)
    if selector is not None:
        target = lib.resolve(latent, selector)["id"]
        bound["entities"] = [row for row in bound["entities"] if row["id"] == target]
    return bound
