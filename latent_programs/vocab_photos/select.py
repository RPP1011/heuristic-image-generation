"""Build a source ledger and selection sheets from local training frames only."""

import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import orjson
from PIL import Image, ImageDraw, ImageFont

from codec import heldout
from partfirst.photos.data import SIZE, roster

CACHE = Path("cache/vocab_photos")
RGB = Path("cache/inverse_frames")


def eligible():
    pool = json.loads(Path("semantic_fit/pool.json").read_bytes())
    sections = [
        *pool.values(),
        json.loads(Path("semantic_fit/roster.json").read_bytes()),
    ]
    excluded = {uid for words in sections for ids in words.values() for uid in ids}
    ids = {int(x) for x in roster(False)} - excluded
    assert not heldout(np.array(list(ids))).any()
    return ids


def write_sources(records):
    """Record per-photo terms exactly as indexed by COCO, separate from generation."""
    picks = json.loads(Path(__file__).with_name("picks.json").read_bytes())
    ids = {p["uid"] for p in picks.values()}
    photos = {x["id"]: x for x in records["images"] if x["id"] in ids}
    licenses = {
        x["id"]: x["url"].replace("http://", "https://") for x in records["licenses"]
    }
    lines = [
        "# Photo sources",
        "",
        "The [COCO Consortium](https://cocodataset.org/#termsofuse) supplied train2017 annotations. Fitted programs use simplified instance polygons, connected color regions and local linear shading.",
        "",
        "Each link points to the photograph's Flickr record using the ID from COCO. The license column reproduces COCO metadata. Original creators and current terms should be checked with the linked source before distributing adaptations. Several records carry noncommercial, share-alike or no-derivatives restrictions.",
        "",
        "| Subject | Image ID | Annotation ID | Flickr record | Indexed photo license |",
        "|---|---:|---:|---|---|",
    ]
    for key, pick in picks.items():
        image = photos[pick["uid"]]
        flickr = image["flickr_url"].split("/")[-1].split("_")[0]
        license_url = licenses[image["license"]]
        tag = license_url.strip("/").split("/")[-2].upper()
        lines.append(
            f"| {key} | {pick['uid']} | {pick['ann']} | [{flickr}](https://www.flickr.com/photo.gne?id={flickr}) | [{tag} 2.0]({license_url}) |"
        )
    Path(__file__).with_name("SOURCES.md").write_text("\n".join(lines) + "\n")


def ledger():
    ids = eligible()
    with ZipFile("cache/knowledge/annotations.zip") as archive:
        records = orjson.loads(archive.read("annotations/instances_train2017.json"))
    write_sources(records)
    sizes = {
        x["id"]: (x["width"], x["height"]) for x in records["images"] if x["id"] in ids
    }
    categories = {x["id"]: x["name"] for x in records["categories"]}
    candidates = defaultdict(list)
    for a in records["annotations"]:
        uid = a["image_id"]
        if uid not in sizes or a["iscrowd"]:
            continue
        label = categories[a["category_id"]]
        if label == "person":
            continue
        w, h = sizes[uid]
        ratio = a["area"] / (w * h)
        if ratio < 0.015:
            continue
        x, y, bw, bh = a["bbox"]
        edges = sum([x <= 2, y <= 2, w - x - bw <= 2, h - y - bh <= 2])
        area = ratio**0.46
        fill = a["area"] / (bw * bh)
        score = (
            area
            * (0.65 + 0.35 * fill)
            * (0.5**edges)
            * (0.9 ** (len(a["segmentation"]) - 1))
        )
        candidates[label].append(
            {
                "uid": uid,
                "ann": a["id"],
                "size": sizes[uid],
                "poly": a["segmentation"],
                "score": score,
            }
        )
    output = {
        name: sorted(rows, key=lambda r: -r["score"])[:8]
        for name, rows in sorted(candidates.items())
    }
    CACHE.mkdir(exist_ok=True, parents=True)
    (CACHE / "ledger.json").write_bytes(orjson.dumps(output))
    return output


def get(row):
    w, h = row["size"]
    size = np.round(np.array([w, h]) * SIZE / max(w, h)).astype(int)
    offset = (SIZE - size) // 2
    polys = [np.array(a).reshape(-1, 2) * size / [w, h] + offset for a in row["poly"]]
    uid = row["uid"]
    rgb = np.array(Image.open(RGB / f"{uid}-frame.rgb.png"))
    mask = np.zeros(rgb.shape[:2], dtype="uint8")
    for p in polys:
        cv2.fillPoly(mask, [np.round((p - 0.5) * 16).astype("i4")], 1, shift=4)
    return polys, rgb, mask


def choices(data):
    for start in range(0, len(data), 20):
        rows = list(data.items())[start : start + 20]
        im = Image.new("RGB", (1110, 30 + 92 * len(rows)), (230, 232, 234))
        draw = ImageDraw.Draw(im)
        font = ImageFont.truetype("tabby/fonts/OpenSans-Regular.ttf", 14)
        for i in range(8):
            draw.text((140 + i * 120, 0), str(i), font=font, fill="black")
        for i, (name, items) in enumerate(rows):
            draw.text((0, 52 + 92 * i), name, font=font, fill="black")
            for j, item in enumerate(items):
                _polys, rgb, mask = get(item)
                x, y, w, h = cv2.boundingRect(mask)
                scale = min(115 / w, 88 / h)
                rgb[mask == 0] = [210, 216, 221]
                piece = Image.fromarray(rgb[y : y + h, x : x + w]).resize(
                    (round(w * scale), round(h * scale))
                )
                im.paste(piece, (140 + j * 120, 30 + i * 92))
        im.save(CACHE / f"choose{start}.png")


if __name__ == "__main__":
    data = ledger()
    print(list(data), flush=True)
    choices(data)
