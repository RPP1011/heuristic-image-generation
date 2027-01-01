"""Build evaluation targets, never encoder inputs, for the local COCO photos.

Every original instance gets one editable piece, including small objects and
crowds. The exact annotation ID, extent and approximation type live alongside
the latent. Optional review notes refer to the unpadded 160-pixel frame.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from .catalog import DEFAULT, ROOT
from .generalize_study import splits
from .structural_study import references


def inventory():
    groups, small = splits()
    extra = {int(f.stem) for f in (ROOT / "cache/contours").glob("[0-9]*.jpg")}
    known = {uid for ids in groups.values() for uid in ids}
    groups["extension"] = sorted(extra - known)
    if len(groups["extension"]) != 1932:
        raise ValueError("The pool of extra images changed")
    return groups, small


def categories(archive):
    """Load just the shared names from the smaller validation metadata."""
    with ZipFile(archive) as z:
        data = json.loads(z.read("annotations/instances_val2017.json"))
    return {row["id"]: row["name"].replace(" ", "_") for row in data["categories"]}


def rectangle(box):
    x, y, r, b = box
    return np.array([[x, y], [r, y], [r, b], [x, b]], float)


def bounds(q):
    return np.r_[q.min(0), q.max(0)]


def simplify(obj, box):
    if obj["iscrowd"]:
        # A crowd is one group. A box is explicitly marked as an extent.
        return rectangle(box), "crowd_extent"
    polys = [
        np.array(v, dtype="f").reshape(-1, 2)
        for v in obj["segmentation"]
        if len(v) >= 6
    ]
    if not polys:
        return rectangle(box), "extent"
    if len(polys) > 1:
        poly = cv2.convexHull(np.vstack(polys)).reshape(-1, 2)
        kind = "multipart_hull"
    else:
        poly = polys[0]
        kind = "contour"
    epsilon = 0.001 * cv2.arcLength(poly, True)
    while len(poly) > 12 and epsilon > 0:
        new = cv2.approxPolyDP(poly, epsilon, True).reshape(-1, 2)
        if len(new) < 3:
            return rectangle(box), "extent"
        poly = new
        epsilon *= 1.45
    return poly, kind


def quantize(q, size):
    """The same aspect-preserving 256-square frame as the scene compiler."""
    size = np.asarray(size, dtype=float)
    view = np.maximum(1, np.rint(size * 256 / max(size)))
    xy = np.clip(q, 0, size) * view / size + (256 - view) / 2
    poly = np.rint(xy).astype("i4")
    if len(poly) <= 12 and cv2.contourArea(poly) > 0:
        return poly, False
    # Preserve a tiny object's address even when rounding has collapsed it.
    a = np.minimum(255, np.floor(xy.min(0)))
    b = np.maximum(a + 1, np.ceil(xy.max(0)))
    return rectangle([*a, *b]).astype("i4"), True


def parent_index(objects, role, box):
    """Prefer containment, then greatest overlap and nearest center."""

    def rank(item):
        _, obj = item
        a, b = np.split(box, 2)
        c, d = np.split(obj, 2)
        overlap = np.maximum(0, np.minimum(b, d) - np.maximum(a, c)).prod()
        return overlap / max(1, (b - a).prod()), -np.linalg.norm((a + b - c - d) * 0.5)

    options = objects.get(role.replace(" ", "_"), [])
    if not options:
        raise ValueError(f"No reviewed parent for {role}")
    return max(options, key=rank)[0]


def target(uid, ref, classes, review, version):
    size = np.array(ref["size"])
    small = np.rint(size * 160 / max(size))
    pieces = []
    links = []
    objects = {}

    def add(role, form, poly, link, parent=None):
        q, expanded = quantize(poly, size)
        part = {"role": role, "form": form, "outline": q.ravel().tolist()}
        if parent is not None:
            part["parent"] = parent
        if expanded:
            link["quantized_extent"] = True
        link["path"] = f"/structure/pieces/{len(pieces)}"
        links.append(link)
        pieces.append(part)

    def supplement(row):
        role, form, coords, *parents = row
        poly = (
            rectangle(coords) if len(coords) == 4 else np.array(coords).reshape(-1, 2)
        )
        if (
            len(poly) > 12
            or len(poly) < 3
            or (poly < 0).any()
            or (poly > small + 1).any()
        ):
            raise ValueError(f"Invalid review outline in {uid}: {row}")
        poly = poly * size / small
        box = bounds(poly)
        parent = parent_index(objects, parents[0], box) if parents else None
        add(
            role,
            form,
            poly,
            {"source": "agent_review", "box": box.round(2).tolist()},
            parent,
        )

    for row in review:
        if len(row) == 3:
            supplement(row)
    # Stable draw order, with smaller visible fragments on top. This order
    # is an approximation and does not override the annotation geometry.
    for obj in sorted(ref["categories"], key=lambda o: -o["area"]):
        role = classes[obj["category_id"]]
        x, y, w, h = obj["bbox"]
        box = np.array([x, y, x + w, y + h])
        poly, kind = simplify(obj, box)
        objects.setdefault(role, []).append((len(pieces), box))
        add(
            role,
            "slab",
            poly,
            {
                "source": "coco",
                "id": obj["id"],
                "shape": kind,
                "box": box.round(3).tolist(),
            },
        )
    for row in review:
        if len(row) > 3:
            supplement(row)
    if len(pieces) > 96:
        raise ValueError(f"Too many pieces in {uid}")
    return {
        "id": uid,
        "size": size.tolist(),
        "links": links,
        "latent": {
            "vocabulary": version,
            "instances": [],
            "structure": {"pieces": pieces},
        },
    }


def build(refs, classes, dest):
    notes = json.loads((ROOT / "run/shared_vocab/scene_notes35.json").read_bytes())
    version = json.loads(DEFAULT.read_bytes())["version"]
    counts = Counter()
    seen = set()
    with ZipFile(dest, "w", ZIP_DEFLATED) as z:
        for uid, ref in sorted(refs.items(), key=lambda item: int(item[0])):
            result = target(int(uid), ref, classes, notes.get(str(uid), []), version)
            latent = result.pop("latent")
            for link in result["links"]:
                counts[link.get("shape", "agent_review")] += 1
                counts["quantized_extent"] += int(link.get("quantized_extent", False))
                if "id" in link:
                    if link["id"] in seen:
                        raise ValueError("Duplicate annotation")
                    seen.add(link["id"])
            z.writestr(f"{uid}/latent.json", json.dumps(latent, separators=(",", ":")))
            z.writestr(f"{uid}/origins.json", json.dumps(result, separators=(",", ":")))
        summary = {
            "images": len(refs),
            "annotations": len(seen),
            "counts": dict(counts),
        }
        z.writestr("summary.json", json.dumps(summary, indent=2))
        z.writestr(
            "README.txt",
            """Evaluation references for the local COCO train2017 images. These are supplied
annotations and agent-reviewed details. Do not use them as encoder results.

Use the same shared_vocab render command on any latent.json. For the corresponding
source image, origins.json lists the annotation ID and unpadded [left,top,right,bottom]
box in original image coordinates for each piece. The contours are reduced to at most
12 vertices. Multipart hulls bridge disconnected fragments. Crowds use one group
extent. Very small fragments may be represented by a minimum rectangle. Appearance
and draw order are schematic. Each assigned name is a queryable role. These files
do not establish recognition of a class, full pixel coverage or depth ordering.

Source: COCO train2017 instance annotations, https://cocodataset.org/#termsofuse
COCO annotations are CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
No source photographs are included.
""",
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    names = categories(args.archive)
    groups, _ = inventory()
    ids = {uid for ids in groups.values() for uid in ids}
    refs = references(args.archive, ids, categories=names)
    if len(refs) != len(ids):
        raise ValueError("Missing images in annotation archive")
    print(build(refs, names, args.output))


if __name__ == "__main__":
    main()
