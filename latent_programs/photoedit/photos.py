"""Development cases from human color terms in COCO 2017 validation captions."""

import hashlib
import json
import re
import shutil
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw

from regions.fit import ARCHIVE

ROOT = Path("cache/photoedit")
PHOTOS = ROOT / "photos"
ZIP = Path("cache/regions/coco.zip")
BASE = "https://s3.amazonaws.com/images.cocodataset.org/"
COLORS = {
    "red": "blue",
    "orange": "blue",
    "yellow": "purple",
    "green": "pink",
    "blue": "red",
    "pink": "green",
    "purple": "yellow",
}


def download(remote, dest):
    if dest.is_file():
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part")
    for attempt in range(3):
        try:
            with urlopen(BASE + remote, timeout=40) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            tmp.replace(dest)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def cases():
    download("annotations/annotations_trainval2017.zip", ZIP)
    if hashlib.sha256(ZIP.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Unexpected annotation archive")
    with zipfile.ZipFile(ZIP) as z:
        data = json.loads(z.read("annotations/instances_val2017.json"))
        captions = json.loads(z.read("annotations/captions_val2017.json"))
    names = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i for i in data["images"]}
    caps = defaultdict(list)
    for a in captions["annotations"]:
        caps[a["image_id"]].append(a["caption"].lower())
    by = defaultdict(list)
    for a in data["annotations"]:
        by[a["image_id"], names[a["category_id"]]].append(a)
    for (image_id, noun), anns in sorted(by.items()):
        im = images[image_id]
        if len(anns) != 1 or anns[0]["iscrowd"] or im["license"] not in (4, 7, 9, 10):
            continue
        pattern = r"\b(" + "|".join(COLORS) + ") " + re.escape(noun) + r"\b"
        colors = {c for cap in caps[image_id] for c in re.findall(pattern, cap)}
        if len(colors) != 1:
            continue
        color = colors.pop()
        command = f"Turn the {color} {noun} {COLORS[color]}."
        yield im, anns[0], command


def mask(im, ann):
    bitmap = Image.new("1", (im["width"], im["height"]))
    draw = ImageDraw.Draw(bitmap)
    for poly in ann["segmentation"]:
        draw.polygon(poly, fill=1)
    return np.asarray(bitmap, dtype=bool)


def fetch(im):
    dest = PHOTOS / im["file_name"]
    download("val2017/" + im["file_name"], dest)
    with Image.open(dest) as img:
        assert img.size == (im["width"], im["height"])
        img.load()
    return hashlib.sha256(dest.read_bytes()).hexdigest()


if __name__ == "__main__":
    images = {i["id"]: i for i, _, _ in cases()}
    with ThreadPoolExecutor(5) as pool:
        digests = dict(zip(images, pool.map(fetch, images.values())))
    print(len(digests), "photos")
    (ROOT / "digests.json").write_text(json.dumps(digests, indent=2) + "\n")
