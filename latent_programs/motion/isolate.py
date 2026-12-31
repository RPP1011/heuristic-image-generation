"""Fixed-rule retrieval with aligned uCO3D foreground masks and competing controls."""

import hashlib
import json
import sqlite3
import zipfile
import zlib
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

import codec
from motion import identity, real

ROOT = real.ROOT


def _entries(directory, ids):
    with zipfile.ZipFile(
        real._Window(directory, real.SIZE - len(directory))
    ) as archive:
        entries = sorted(archive.infolist(), key=lambda x: x.header_offset)
        videos = [
            e.filename.split("/")
            for e in entries
            if e.filename.endswith("/rgb_video.mp4")
        ]
        groups = [v[1] for v in videos]
        selected = {}
        for entry, after in pairwise(entries):
            name = entry.filename
            if name.endswith("/mask_video.mkv"):
                seq = name.split("/")[-2]
                if seq in ids:
                    selected[seq] = (entry, after.header_offset)
        if set(selected) != set(ids):
            raise ValueError("missing required uCO3D masks")
    return selected, groups


def stage(ids):
    index = ROOT / "isolate_directory.bin"
    if not index.exists():
        index.write_bytes(real._directory())
    directory = index.read_bytes()
    selected, groups = _entries(directory, ids)
    byte_count = sum(stop - e.header_offset for e, stop in selected.values())
    if byte_count > 32_000_000:
        raise ValueError("unexpected mask download size")
    hashes = {}
    for seq, (entry, stop) in selected.items():
        path = ROOT / f"{seq}.mkv"
        if not path.exists() or zlib.crc32(path.read_bytes()) != entry.CRC:
            start = entry.header_offset
            with zipfile.ZipFile(
                real._Window(directory, real.SIZE - len(directory))
            ) as archive:
                archive.fp = real._Window(real._fetch(start, stop), start)
                data = archive.read(entry.filename)
            path.write_bytes(data)
        hashes[seq] = hashlib.sha256(path.read_bytes()).hexdigest()
        print("verified", seq, flush=True)
    return {
        "revision": real.REVISION,
        "sequences": len(groups),
        "categories": len(set(groups)),
        "mask_sha256": hashes,
        "mask_ranges_bytes": byte_count,
    }


def crop(rgb, mask, side=256):
    """Isolate before any resampling. Preserve aspect and add neutral padding."""
    y, x = np.nonzero(mask)
    if len(x) == 0:
        raise ValueError("empty foreground")
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    cut = mask[box]
    image = np.where(cut[..., None], rgb[box], 128).astype(np.uint8)
    shape = np.array(cut.shape)
    h, w = np.maximum(1, np.rint(shape * (side - 16) / max(shape)).astype(int))
    out = np.full((side, side, 3), 128, np.uint8)
    support = np.zeros((side, side), np.float32)
    top = (side - h) // 2
    left = (side - w) // 2
    loc = np.s_[top : top + h, left : left + w]
    out[loc] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    support[loc] = cv2.resize(
        cut.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA
    )
    return out, support


def _capture(data, k, db):
    seq = str(data["ids"][k])
    mp4 = ROOT / f"{seq}.mp4"
    if hashlib.sha256(mp4.read_bytes()).hexdigest() != str(data["sha256"][k]):
        raise ValueError("RGB source hash mismatch")
    rgb = cv2.VideoCapture(str(mp4))
    masks = cv2.VideoCapture(str(ROOT / f"{seq}.mkv"))
    result = []
    try:
        fps = masks.get(cv2.CAP_PROP_FPS)
        mismatch = abs(data["timestamps"][k] * fps - data["frame_indices"][k])
        if mismatch.max() > 1:
            raise ValueError("mask time mismatch")
        current = -1
        for v, target in enumerate(data["frame_indices"][k]):
            while current < target:
                if not masks.grab() or not rgb.grab():
                    raise ValueError(f"missing frame {seq} {target}")
                current += 1
            ok, frame = rgb.retrieve()
            ok_mask, m = masks.retrieve()
            if not ok or not ok_mask or frame.shape != m.shape:
                raise ValueError("missing or misaligned source")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            small = cv2.resize(frame, (128, 128), interpolation=cv2.INTER_AREA)
            if not np.array_equal(small, data["rgb"][k, v]):
                raise ValueError("RGB frame differs from original identity probe")
            fg = m[..., 0] > 127
            number = int(data["frame_numbers"][k, v])
            expected = db.execute(
                "SELECT _mask_mass FROM frame_annots WHERE sequence_name=? AND frame_number=?",
                (seq, number),
            ).fetchone()[0]
            err = abs(float(fg.sum()) - expected) / expected
            original = cv2.resize(
                fg.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA
            )
            obj, isolated = crop(frame, fg)
            result.append((original, obj, isolated, err))
    finally:
        rgb.release()
        masks.release()
    return result


def extract(data):
    db = sqlite3.connect(f"file:{ROOT}/metadata.sqlite?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        rows = []
        for k in range(len(data["ids"])):
            records = _capture(data, k, db)
            rows.extend(records)
            print(
                data["classes"][k],
                "mass discrepancy",
                max(r[-1] for r in records),
                flush=True,
            )
    finally:
        db.close()
    return tuple(np.stack(v) for v in zip(*rows, strict=True))


# All negatives receive the same reference indices. Extra views are pooled
# by maximum similarity, with no query angle lookup or threshold fitting.
GALLERIES = {
    "one": (1,),
    "three": (3,),
    "six": (6,),
    "far3": (5, 6, 7),
    "spread3": (3, 6, 9),
}


def _local(rgb, support, detector):
    valid = support.astype(np.uint8)
    dist = cv2.distanceTransform(valid, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray[~support] = 128
    points, desc = detector.detectAndCompute(gray, valid * 255)
    # A descriptor samples well beyond its center. Keep a conservative
    # radius around it, measured relative to the SIFT keypoint diameter.
    keep = [
        i
        for i, p in enumerate(points)
        if dist[round(p.pt[1]), round(p.pt[0])] > 5.5 * p.size + 1
    ]
    if not keep:
        return np.empty((0, 2), np.float32), None
    return np.array([points[i].pt for i in keep], np.float32), desc[keep]


def describe(images, coverage, book):
    """Discard mixed cells, erode by one pixel, then encode selected cells."""
    detector = cv2.SIFT_create(nfeatures=300)
    color = []
    gray = []
    points = []
    cells = []
    for image, alpha in zip(images, coverage, strict=True):
        safe = cv2.erode((alpha >= 0.99999).astype(np.uint8), np.ones((3, 3), np.uint8))
        h, w = safe.shape
        valid = safe.reshape(h // 4, 4, w // 4, 4).all((1, 3))
        crop = np.where(safe[..., None], image, 128).astype(np.uint8)
        grid = codec.encode(crop[None], book)
        rendered = np.rint(codec.render(grid, book)[0]).astype(np.uint8)
        levels = grid[0, ..., :3][valid].astype(int)
        color.append(np.bincount((levels // 4) @ [64, 8, 1], minlength=512))
        gray.append(np.bincount(levels.sum(1) // 12, minlength=8))
        cells.append(int(valid.sum()))
        points.append(_local(rendered, valid.repeat(4, 0).repeat(4, 1), detector))
    return {
        "color": identity._root_hist(np.stack(color)),
        "gray": identity._root_hist(np.stack(gray)),
        "sift": points,
    }, cells


def matrices(features, n):
    """Score only query-reference pairs needed by the frozen galleries."""
    offsets = sorted({d for gallery in GALLERIES.values() for d in gallery})
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rows = np.arange(12 * n)
    scores = {}
    for k in offsets:
        gallery = np.arange(n) * 12 + ((rows % 12 + k) % 12)[:, None]
        scores[k] = {}
        for feature, values in features.items():
            if feature == "sift":
                scores[k][feature] = np.array(
                    [
                        [identity.match(values[i], values[j], matcher) for j in js]
                        for i, js in enumerate(gallery)
                    ]
                )
            else:
                scores[k][feature] = np.einsum("ik,ijk->ij", values, values[gallery])
    return scores


def retrieve(scores, classes):
    summary = {}
    traces = []
    for gallery, offsets in GALLERIES.items():
        summary[gallery] = {}
        for feature in scores[offsets[0]]:
            matrix = np.stack([scores[k][feature] for k in offsets], axis=-1)
            records = []
            for i, row in enumerate(matrix):
                seq, q = divmod(i, 12)
                choice = identity.decision(row.max(axis=1), seq)
                choice.update(
                    id=seq, query=q, best_positive=(q + offsets[row[seq].argmax()]) % 12
                )
                records.append(choice)
            summary[gallery][feature] = identity.summarize(records, classes)
            traces.append(
                {
                    "gallery": gallery,
                    "feature": feature,
                    "queries": [
                        [
                            r["winner"],
                            r["ties"],
                            r["true"],
                            r["best_positive"],
                            r["rival"],
                            r["rival_score"],
                            r["credit"],
                        ]
                        for r in records
                    ],
                }
            )
    return summary, traces


def swap(fg, bg, n):
    """Counterfactual color *histograms* only, with no composite images.

    Replace background proportions at the query view while keeping the
    host's foreground and background masses. Gallery proportions stay intact.
    """
    colors, counts = fg
    backdrop, background = bg
    a = colors**2 * np.asarray(counts)[:, None]
    b = np.asarray(background)[:, None]
    reference = identity._root_hist(a + b * backdrop**2)
    original = []
    host = []
    donor = []
    for i in range(n * 12):
        seq, q = divmod(i, 12)
        gallery = reference[np.arange(n) * 12 + (q + 6) % 12]
        original.append(identity.decision(gallery @ reference[i], seq)["credit"])
        for j in range(n):
            if j == seq:
                continue
            altered = identity._root_hist(
                (a[i] + b[i] * backdrop[j * 12 + q] ** 2)[None]
            )[0]
            scores = gallery @ altered
            host.append(identity.decision(scores, seq)["credit"])
            donor.append(identity.decision(scores, j)["credit"])
    return {
        "offset": 6,
        "trials": len(host),
        "original": float(np.mean(original)),
        "follows_object": float(np.mean(host)),
        "follows_background": float(np.mean(donor)),
        "other": float(1 - np.mean(host) - np.mean(donor)),
    }


def evaluate(data, extracted, book):
    soft, crops, isolated, error = extracted
    classes = data["classes"]
    n = len(classes)
    if soft.shape != (n * 12, 128, 128) or not np.isfinite(error).all():
        raise ValueError("need twelve registered masks per sequence")
    original = data["rgb"].reshape(-1, 128, 128, 3)
    report = {
        "ids": data["ids"].tolist(),
        "classes": classes.tolist(),
        "chance": 1 / n,
        "sequences": n,
        "queries_per_condition": 12 * n,
        "galleries": GALLERIES,
        "trace_fields": [
            "winner",
            "n_tied",
            "true_score",
            "best_positive_view",
            "rival",
            "rival_score",
            "credit",
        ],
        "trace_order": "sequence index then query view 0..11. Indexing starts at 0. Ties get uniform credit.",
        "mask_fraction": soft.mean(axis=(1, 2)).reshape(n, 12).tolist(),
        "mask_relative_mass_error": error.reshape(n, 12).tolist(),
        "summary": {},
        "traces": {},
        "support": {},
    }
    colors = {}
    for name, images, coverage in [
        ("foreground", original, soft),
        ("background", original, 1 - soft),
        ("crop", crops, isolated),
    ]:
        features, cells = describe(images, coverage, book)
        colors[name] = features["color"], cells
        if name == "crop":
            # Soft-mask cosine similarity on the normalized supports.
            low = np.stack(
                [
                    cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA)
                    for m in isolated
                ]
            ).reshape(12 * n, -1)
            features["silhouette"] = low / np.maximum(
                np.linalg.norm(low, axis=1, keepdims=True), 1e-9
            )
        support = [len(p) for p, d in features["sift"]]
        report["support"][name] = {"cells": cells, "keypoints": support}
        summary, trace = retrieve(matrices(features, n), classes)
        report["summary"][name] = summary
        report["traces"][name] = trace
        for key, results in summary.items():
            print(
                name,
                key,
                {
                    k: (round(r["accuracy"], 3), r["queries_with_true_evidence"])
                    for k, r in results.items()
                },
                flush=True,
            )
    report["histogram_swap"] = swap(colors["foreground"], colors["background"], n)
    return report


def main():
    cv2.setNumThreads(1)
    with np.load(ROOT / "real.npz") as f:
        data = dict(f)
    provenance = stage(data["ids"].tolist())
    arrays = extract(data)
    result = evaluate(data, arrays, np.load("run/book.npy"))
    result["archive"] = provenance
    result["rgb_sha256"] = data["sha256"].tolist()
    result["opencv"] = cv2.__version__
    result["book_sha256"] = hashlib.sha256(
        Path("run/book.npy").read_bytes()
    ).hexdigest()
    with open("run/motion_isolate.json", "w") as fp:
        json.dump(result, fp, separators=(",", ":"), allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
