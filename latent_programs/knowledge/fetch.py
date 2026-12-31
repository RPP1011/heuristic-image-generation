"""Stage public inputs in ignored caches. Read RGB only from the HF mirrors."""

import argparse
import hashlib
import io
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import orjson
from PIL import Image

from codec import encode

from .narratives import packed, source

ROOT = Path("cache/knowledge")
LN = "https://storage.googleapis.com/localized-narratives/annotations/"
VLN = "https://storage.googleapis.com/video-localized-narratives/"
OVIS = (
    "https://huggingface.co/datasets/QuanzhuNiu/OVIS_RGBD/resolve/"
    "131d2a61dfb2130d15a8f766c0b15d5090af5397/train/"
)


def digest(path):
    with source(path) as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(name, url, max_bytes=2**31, prefix=False):
    dest = ROOT / name
    if not dest.exists() and not packed(dest):
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = dest.with_suffix(".part")
        if shutil.disk_usage(ROOT).free < max_bytes + 512 * 1024**2:
            raise OSError("insufficient space for bounded download")
        bounds = ["--max-filesize", str(max_bytes)]
        if prefix:
            bounds.extend(["--range", f"0-{max_bytes - 1}"])
        subprocess.run(
            [
                "curl",
                *bounds,
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "3",
                "--connect-timeout",
                "15",
                "--max-time",
                "500",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        if prefix:
            if tmp.stat().st_size != max_bytes:
                raise ValueError("truncated range")
            with tmp.open("r+b") as f:
                data = f.read()
                f.truncate(data.rindex(b"\n") + 1)
        tmp.replace(dest)
    return dest


def pixels(content):
    with Image.open(io.BytesIO(content)) as im:
        return np.asarray(im.convert("RGB").resize((128, 128), Image.Resampling.BOX))


def coco(index):
    import pyarrow.parquet as pq

    dest = ROOT / f"coco{index:02}.npz"
    if dest.exists():
        return
    urls = [
        x for x in Path("shards.txt").read_text().splitlines() if "datasets/coco/" in x
    ]
    name = f"shard{index:02}.parquet"
    src = ROOT / name
    owned = not src.exists()
    get(name, urls[index], max_bytes=768 * 1024**2)
    book = np.load("run/book.npy")
    ids, grids = [], []
    for batch in pq.ParquetFile(src).iter_batches(48, columns=["image_id", "image"]):
        rows = batch.to_pylist()
        ids.extend(int(x["image_id"]) for x in rows)
        grids.append(
            encode(np.stack([pixels(x["image"]["bytes"]) for x in rows]), book)
        )
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream, ids=ids, grids=np.concatenate(grids), sha=digest(src))
    tmp.replace(dest)
    if owned:
        src.unlink()  # only the temporary parquet downloaded by this call
    print(dest, len(ids), flush=True)


def metadata(i):
    if i == "ovis":
        get("vng.zip", VLN + "vng.zip")
        p = get("ovis.jsonl", VLN + "vidlns/OVIS_train.jsonl")
    elif i == "open":
        p = get(
            "open.jsonl",
            LN + "open_images_validation_localized_narratives.jsonl",
            24 * 1024**2,
            prefix=True,
        )
    elif i == "evaluation":
        get(
            "annotations.zip",
            "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
            253000000,
        )
        p = get(
            "wordnet.zip",
            "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
            16000000,
        )
    elif i == "open-all":
        p = get(
            "open-all.jsonl", LN + "open_images_validation_localized_narratives.jsonl"
        )
    else:
        p = get(
            f"ln{i}.jsonl",
            LN + f"coco_train_localized_narratives-{i:05}-of-00004.jsonl",
        )
    print(p, digest(p), flush=True)


def records(name):
    with source(ROOT / name) as f:
        for row in f:
            yield orjson.loads(row)


def video_split():
    with ZipFile(ROOT / "vng.zip") as z:
        train, test = [
            set(z.read("vng/OVIS_VNG/split/" + k + ".txt").decode().split())
            for k in ("train", "test")
        ]
    assert train.isdisjoint(test)
    return train, test


def subset(keys, limit):
    return sorted(set(keys), key=lambda s: hashlib.sha256(s.encode()).digest())[:limit]


def frame(job):
    name, url = job
    dest = ROOT / (name + ".npy")
    if dest.exists():
        return
    try:
        raw = get(name + ".img", url, 16 * 1024**2)
        x = pixels(raw.read_bytes())
        with dest.with_suffix(".part").open("wb") as f:
            np.save(f, x)
        dest.with_suffix(".part").replace(dest)
    except (subprocess.CalledProcessError, OSError):
        print("unavailable", name, flush=True)


def selected_videos(limit):
    clips = {v["video_id"]: v["keyframe_names"] for v in records("ovis.jsonl")}
    return {
        k: clips[k] for ids in video_split() for k in subset(ids & clips.keys(), limit)
    }


def video_jobs(limit):
    for k, names in selected_videos(limit).items():
        for name in names:
            yield f"ovis/{k}/{name}", f"{OVIS}{k}/{name}.png"


def open_jobs(limit, full=False):
    ids = subset(
        (x["image_id"] for x in records("open-all.jsonl" if full else "open.jsonl")),
        limit,
    )
    for k in ids:
        yield (
            "open/" + k,
            f"https://open-images-dataset.s3.amazonaws.com/validation/{k}.jpg",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["metadata", "coco", "ovis", "open"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    parser.add_argument(
        "--full",
        action="store_true",
        help="select full input lists instead of pilot samples",
    )
    a = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        if a.source == "metadata":
            for src in (
                ["ovis", "open-all", "evaluation", 0, 1, 2, 3]
                if a.full
                else ["ovis", "open", "evaluation", 0]
            ):
                metadata(src)
        elif a.source == "coco":
            for i in range(a.limit or (40 if a.full else 6)):
                coco(i)
        else:
            if a.source == "ovis":
                jobs = video_jobs(a.limit or (None if a.full else 32))
            else:
                jobs = open_jobs(a.limit or (None if a.full else 512), a.full)
            list(pool.map(frame, jobs))


if __name__ == "__main__":
    main()
