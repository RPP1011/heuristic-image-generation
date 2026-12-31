"""Make a source-disjoint, paired teaching and evaluation index from real traces."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import orjson

from codec import encode, heldout
from knowledge.fetch import ROOT, digest, records, selected_videos, video_split
from knowledge.observations import aligned, partition

from .data import CACHE, OPEN, VAL, external_ids
from .features import describe


def questions(row, video, seed):
    """Pick an alternative by distance only. Never condition on its label."""
    trace = list(aligned(row, video))
    if not trace:
        return
    rng = np.random.default_rng(seed)
    coords = np.array([[f, y, x] for _, _, f, x, y, _, _ in trace])
    for j, (_, words, frame, x, y, _, _) in enumerate(trace):
        delta = coords - coords[j]
        eligible = np.flatnonzero(
            (delta[:, 0] == 0) & ((delta[:, 1:] ** 2).sum(1) >= 64)
        )
        if len(eligible):
            _, fy, fx = coords[eligible[rng.integers(len(eligible))]]
            yield frame, words, (y, x, fy, fx)


def examples(source, rows, grids, video=False):
    picked = set()
    per_frame = defaultdict(list)
    for j, row in enumerate(rows):
        seed = int.from_bytes(
            hashlib.sha256(f"{source}/{j}".encode()).digest()[:8], "big"
        )
        for frame, words, xy in questions(row, video, seed):
            for word in words:
                if word not in picked:
                    per_frame[frame].append((word, xy))
                    picked.add(word)
    for frame, group in per_frame.items():
        if not 0 <= frame < len(grids):
            raise ValueError("invalid video keyframe")
        field = describe(grids[frame])
        for w, (y, x, fy, fx) in group:
            delta = field[y, x].astype(np.int16) - field[fy, fx]
            yield w, (frame, y, x, fy, fx), delta


def photos(validation, files):
    grids = {}
    for i in range(2 if validation else 6):
        path = CACHE / f"val{i}.npz" if validation else ROOT / f"coco{i:02}.npz"
        with np.load(path) as d:
            files[path.name] = {"source": str(d["sha"]), "grid": digest(path)}
            if validation and str(d["book"]) != files["book"]:
                raise ValueError("different grid book")
            for k, g in zip(d["ids"], d["grids"], strict=True):
                if str(k) in grids:
                    raise ValueError("duplicate photo")
                grids[str(k)] = g
    if validation and len(grids) != 4952:
        raise ValueError("incomplete validation data")
    return grids


def gather(dataset, files):
    if dataset == "video":
        test = video_split()[1]
        videos = selected_videos(32)
        files["vng.zip"] = digest(ROOT / "vng.zip")
        files["ovis.jsonl"] = digest(ROOT / "ovis.jsonl")
        book = np.load("run/book.npy")
        for obj in records("ovis.jsonl"):
            k = obj["video_id"]
            if k not in videos or k not in test:
                continue
            frames = np.stack(
                [np.load(ROOT / "ovis" / k / (n + ".npy")) for n in videos[k]]
            )
            grids = encode(frames, book)
            src = "ovis/" + k
            files[src] = hashlib.sha256(grids.tobytes()).hexdigest()
            yield "video", src, obj["actor_narratives"], grids
        return
    remote = {}
    if dataset == "external":
        allowed = set(external_ids())
        book = np.load("run/book.npy")
        shard = CACHE / "open.npz"
        if shard.exists():
            with np.load(shard, allow_pickle=False) as data:
                ids = data["ids"]
                pictures = data["grids"]
                if (
                    str(data["book"]) != files["book"]
                    or not set(ids) <= allowed
                    or pictures.dtype != np.uint8
                    or len(np.unique(ids)) != len(ids)
                    or pictures.shape != (len(ids), 32, 32, 5)
                ):
                    raise ValueError("invalid external batch")
                remote = dict(zip(ids, pictures, strict=True))
                files["public_batch"] = digest(shard)
        names = [OPEN]
        files["open.jsonl"] = digest(ROOT / "open.jsonl")
    else:
        grids = photos(dataset == "validation", files)
        names = [VAL] if dataset == "validation" else [f"ln{i}.jsonl" for i in range(4)]
        allowed = set(grids)
        if dataset == "train":
            allowed = {i for i in allowed if not heldout(int(i))}
    groups = defaultdict(list)
    for name in names:
        files[name] = digest(ROOT / name)
        for obj in records(name):
            k = str(obj["image_id"])
            if k in allowed:
                # Pack the traces while grouping by source. Drop caption text
                # and metadata outside the aligned utterances.
                groups[k].append(
                    orjson.dumps({key: obj[key] for key in ("timed_caption", "traces")})
                )
        print(name, len(groups), flush=True)
    for k, packed in groups.items():
        items = [orjson.loads(item) for item in packed]
        if dataset == "external":
            src = "open/" + k
            p = ROOT / (src + ".npy")
            if k in remote:
                grid = remote[k][None]
            elif p.exists():
                grid = encode(np.load(p)[None], book)
            else:
                continue
            files[src] = hashlib.sha256(grid.tobytes()).hexdigest()
            yield dataset, src, items, grid
        else:
            src = "coco/" + k
            yield (
                partition(src) if dataset == "train" else dataset,
                src,
                items,
                grids[k][None],
            )


def build(dataset):
    files = {"book": digest(Path("run/book.npy"))}
    tables = defaultdict(list)
    sources = set()
    for fold, source, rows, grids in gather(dataset, files):
        if source in sources:
            raise ValueError("repeated identity")
        sources.add(source)
        for w, address, delta in examples(source, rows, grids, dataset == "video"):
            tables[fold].append((source, w, address, delta))
    report = {"files": files, "joined": len(sources), "folds": {}}
    for fold, rows in tables.items():
        src, words, addresses, features = zip(*rows)
        path = CACHE / (fold + ".npz")
        np.savez(
            path,
            source=src,
            word=words,
            xy=np.array(addresses, np.uint8),
            x=np.stack(features),
        )
        report["folds"][fold] = {
            "sources": len(set(src)),
            "terms": len(set(words)),
            "pairs": len(rows),
            "sha256": digest(path),
        }
    (CACHE / f"{dataset}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(dataset, report["folds"], flush=True)


if __name__ == "__main__":
    import argparse

    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["train", "validation", "external", "video"])
    build(p.parse_args().dataset)
