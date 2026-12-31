"""Map narratives to events without importing any object labels or evaluation masks."""

import argparse
import hashlib
import itertools
import json
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import orjson

from codec import encode, heldout

from .fetch import ROOT, digest, open_jobs, selected_videos, video_split
from .narratives import line_at
from .narratives import source as input_stream

FIELDS = {"place": 16, "color": 64, "detail": 4, "direction": 9, "motion": 9}
DB = ROOT / "events.sqlite"


def bucket(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") % 100


def reserved(word):
    return bucket("type/" + word) < 20


def partition(source, test=False):
    if test:
        return "test"
    i = bucket("split/" + source)
    return "calibrate" if i < 15 else "revision" if i < 35 else "fit"


@dataclass(frozen=True)
class Event:
    source: str
    word: str
    previous: str
    history: tuple
    values: tuple
    foil: tuple
    # Pointers into local raw evidence, never used for prediction.
    record: str
    frame: int
    x: int
    y: int
    samples: int

    def __post_init__(self):
        if not self.word or not self.source:
            raise ValueError("missing identity")
        for row in (self.values, self.history, self.foil):
            if len(row) != len(FIELDS) or any(
                not -1 <= v < n for v, n in zip(row, FIELDS.values())
            ):
                raise ValueError("out-of-vocabulary observation")


def sector(dx, dy, threshold):
    return int(
        (dx > threshold)
        - (dx < -threshold)
        + 1
        + 3 * ((dy > threshold) - (dy < -threshold) + 1)
    )


def aligned(row, video):
    """Use every timed point within an utterance. No future or nearest-word fill."""
    if video:
        zero = row["recording_start_time_ms_since_epoch"]
        words = [
            (w["start_ms"], w["end_ms"], w["referenced_word"])
            for w in row["time_alignment"]
        ]
        points = [
            (p["time_ms_since_epoch"] - zero, p["kf_idx"], p["x"], p["y"])
            for tr in row["traces"]
            for p in tr
        ]
    else:
        words = [
            (w["start_time"], w["end_time"], w["utterance"])
            for w in row["timed_caption"]
        ]
        points = [(p["t"], 0, p["x"], p["y"]) for tr in row["traces"] for p in tr]
    points = sorted(p for p in points if 0 <= p[2] < 1 and 0 <= p[3] < 1)
    last = None
    from bisect import bisect_left

    for i, (a, b, text) in enumerate(words):
        words_here = re.findall("[a-z]{2,}", text.lower())
        path = points[bisect_left(points, (a,)) : bisect_left(points, (b,))]
        if not words_here or not path:
            continue
        frame = Counter(p[1] for p in path).most_common(1)[0][0]
        xy = [(int(x * 32), int(y * 32)) for _, f, x, y in path if f == frame]
        x, y = [sorted(v)[len(xy) // 2] for v in zip(*xy)]
        yield i, words_here, frame, x, y, len(xy), last
        last = words_here[-1]


def events(source, row, grids, record, flows=None):
    result = []
    history = (-1,) * len(FIELDS)
    last = None
    for i, words, frame, x, y, samples, prev in aligned(row, flows is not None):
        if not 0 <= frame < len(grids):
            raise ValueError("invalid frame")
        cell = grids[frame, y, x].astype(int)
        r, g, b = cell[:3] // 8
        color = int(r * 16 + g * 4 + b)
        shift = (
            sector(x - last[0], y - last[1], 2)
            if last is not None and last[2] == frame
            else -1
        )
        motion = -1
        if flows is not None and frame < len(flows):
            u, v = flows[frame][4 * y + 2, 4 * x + 2]
            motion = sector(float(u), float(v), 2)
        values = (y // 8 * 4 + x // 8, color, int(cell[4] // 4), shift, motion)
        result.append(
            (words, prev or "", history, values, f"{record}:{i}", frame, x, y, samples)
        )
        history = values
        last = x, y, frame
    for j, (words, prev, h, v, key, f, x, y, n) in enumerate(result):
        other = (
            result[(j + len(result) // 2) % len(result)][3]
            if len(result) > 1
            else (-1,) * len(FIELDS)
        )
        for word in words:
            yield Event(source, word, prev, h, v, other, key, f, x, y, n)


def read_at(ref):
    """Recover the original trace, including the points omitted by quantization."""
    name, offset, index, utterance = ref.split(":")
    obj = orjson.loads(line_at(ROOT / Path(name).name, int(offset)))
    return (
        obj["actor_narratives"][int(index)] if "actor_narratives" in obj else obj
    ), int(utterance)


def rows(connection, fold):
    for (raw,) in connection.execute(
        "SELECT data FROM event WHERE fold=? ORDER BY rowid", (fold,)
    ):
        obj = orjson.loads(raw)
        for k in ("history", "values", "foil"):
            obj[k] = tuple(obj[k])
        yield Event(**obj)


def frames(images, book):
    import cv2

    from motion.match import displacement

    cv2.setNumThreads(1)
    return encode(images, book), [
        -displacement(b, a) for a, b in itertools.pairwise(images)
    ]


def build(shards, narrations, full=False):
    book = np.load("run/book.npy")
    coco = {}
    files = {"book": digest(Path("run/book.npy"))}
    for j in range(shards):
        with np.load(ROOT / f"coco{j:02}.npz") as d:
            files[f"shard{j:02}"] = str(d["sha"])
            for k, g in zip(d["ids"], d["grids"], strict=True):
                if str(k) in coco:
                    raise ValueError("duplicate image ID")
                coco[str(k)] = g
    tmp = DB.with_suffix(".tmp")
    stats = Counter()
    sources = {}
    video_ids = video_split()
    allowed_videos = set(selected_videos(None if full else 32))
    allowed_images = {name for name, url in open_jobs(None if full else 512, full)}
    open_file = "open-all.jsonl" if full else "open.jsonl"
    names = [f"ln{i}.jsonl" for i in range(narrations)]
    names.extend([open_file, "ovis.jsonl"])
    files["vng.zip"] = digest(ROOT / "vng.zip")
    db = sqlite3.connect(tmp)
    with db:
        db.executescript("""DROP TABLE IF EXISTS event;
        CREATE TABLE event(source TEXT,fold TEXT,word TEXT,data BLOB);
        DROP TABLE IF EXISTS manifest;
        CREATE TABLE manifest(data TEXT);""")
        for name in names:
            p = ROOT / name
            files[name] = digest(p)
            with input_stream(p) as f:
                while True:
                    pos = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    obj = orjson.loads(line)
                    flows = None
                    if name.startswith("ln"):
                        k = str(obj["image_id"])
                        if k not in coco:
                            continue
                        src = f"coco/{k}"
                        fold = partition(src, bool(heldout(int(k))))
                        grids = coco[k][None]
                    elif name == open_file:
                        src = "open/" + obj["image_id"]
                        path = ROOT / (src + ".npy")
                        if src not in allowed_images or not path.exists():
                            continue
                        fold = "external"
                        grids = encode(np.load(path)[None], book)
                    else:
                        k = obj["video_id"]
                        src = "ovis/" + k
                        paths = [
                            ROOT / src / (n + ".npy") for n in obj["keyframe_names"]
                        ]
                        if k not in allowed_videos or not all(
                            p.is_file() for p in paths
                        ):
                            continue
                        if k not in video_ids[0] | video_ids[1]:
                            raise ValueError("unassigned video")
                        fold = partition(src, k in video_ids[1])
                        grids, flows = frames(
                            np.stack([np.load(p) for p in paths]), book
                        )
                    if sources.setdefault(src, fold) != fold:
                        raise ValueError("identity leakage")
                    if flows is not None or fold == "external":
                        files[src] = hashlib.sha256(grids.tobytes()).hexdigest()
                    for a, row in enumerate(obj.get("actor_narratives", [obj])):
                        for e in events(src, row, grids, f"{name}:{pos}:{a}", flows):
                            db.execute(
                                "INSERT INTO event VALUES(?,?,?,?)",
                                (src, fold, e.word, orjson.dumps(asdict(e))),
                            )
                            stats[fold] += 1
            print(name, stats, flush=True)
        db.executescript("""CREATE INDEX by_source ON event(source);
        CREATE INDEX by_word ON event(word);
        CREATE INDEX by_fold ON event(fold);""")
        summary = {
            "files": files,
            "events": stats,
            "photos": len(coco),
            "units": Counter(s.split("/")[0] + "/" + k for s, k in sources.items()),
        }
        db.execute("INSERT INTO manifest VALUES(?)", (json.dumps(summary),))
    db.close()
    tmp.replace(DB)
    print(stats, summary["units"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int)
    parser.add_argument("--narrations", type=int)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    build(
        args.shards or (40 if args.full else 6),
        args.narrations or (4 if args.full else 1),
        args.full,
    )
