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
    # A shared definition can contribute many distinct projected occurrences.
    if row.get("kind") == "content":
        return "/occurrences/" + row["id"]
    return "/" + "/".join(map(str, row["path"]))


def project_views(source, report):
    """Project authored local views into their original visible host. No new area credit."""
    import cv2

    from .faces import spans
    from .residual import evidence_mask

    x, y, r, b = source["content_box"]
    u, v, w, h = source["scene_viewport"]
    m = source["measurements"]
    mask = None
    previous = None
    for row in report["entities"]:
        if row["kind"] != "content" or pointer(row) in m:
            continue
        host = row["index"]
        if previous != host:
            mask = evidence_mask(source["size"], m[f"/structure/pieces/{host}"])
            previous = host
        polygon = []
        footprint = np.zeros(mask.shape, "u1")
        if row["roots"]:
            vertices = report["scene"]["surfaces"][row["roots"][0]]["outline"]
            poly = (np.array(vertices).reshape(-1, 2) - [u, v]) * [
                (r - x) / w,
                (b - y) / h,
            ] + [x, y]
            polygon = poly.round(3).ravel().tolist()
            cv2.fillPoly(
                footprint, [np.rint((poly - 0.5) * 256).astype("i4")], 1, shift=8
            )
        ys, xs = np.where(mask & footprint.astype(bool))
        m[pointer(row)] = {
            "method": "projected illustration",
            "unverified": True,
            "polygon": polygon,
            "spans": spans(ys, xs) if len(ys) else [],
            "pixels": len(ys),
        }


def bind_source(source, latent, entities):
    """Refresh names and renderer roots. Never relocate observations after an edit."""
    measurements = source["measurements"]
    if len(measurements) != len(entities) or set(measurements) != {
        pointer(row) for row in entities
    }:
        raise ValueError("Source measurements and latent entities differ")
    header = {k: v for k, v in source.items() if k != "measurements"}
    if "rule_tests" in source:
        header["coverage_basis"] = (
            "Projected extent of rule hypotheses. No recognition score."
        )
    if any(m.get("method") == "reviewed outline" for m in measurements.values()):
        header["coverage_basis"] = (
            "Manual outline extent, including assigned background. No recognition score."
        )
        objects = {
            pointer(row): measurements[pointer(row)]
            for row in entities
            if row["kind"] == "piece" and row["role"] not in ("wall", "window", "floor")
        }
        header["coverage_without_room_planes"] = coverage(
            {**source, "measurements": objects}
        )
    # Keep the older coverage figure visible even when surfaces cover most
    # of the photo. A material match leaves object identity unresolved.
    if "faces" in latent.get("structure", {}):
        earlier = {
            path: m
            for path, m in measurements.items()
            if not path.startswith("/structure/faces/")
        }
        header["coverage_before_surfaces"] = coverage(
            {**source, "measurements": earlier}
        )

    def attach_evidence(row):
        evidence = measurements[pointer(row)]
        if evidence.get("inferred_role") and evidence["inferred_role"] == row.get(
            "role"
        ):
            row = {**row, "source": "rules"}
        return {**row, "evidence": evidence}

    return {
        **header,
        "coverage": coverage(source),
        "latent_sha256": fingerprint(latent),
        "entities": [attach_evidence(row) for row in entities],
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
        # Parts reference earlier parents, so one pass includes all descendants.
        selected = {target}
        for row in bound["entities"]:
            if row.get("parent") in selected:
                selected.add(row["id"])
        bound["entities"] = [row for row in bound["entities"] if row["id"] in selected]
        bound["selected_coverage"] = coverage(bound)
    return bound
