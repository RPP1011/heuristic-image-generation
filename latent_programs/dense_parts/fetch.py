"""Small development sample. Keep only resized gray images and polygon labels."""

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CACHE = Path(__file__).resolve().parents[1] / "cache/pair"
PIN = "c8a37f31d9334427bf6c8155af10506706241f9b"
ADE = "bbf21e2662a83fa741b7daac9cfd5a074b1b1056"
SYNSETS = [
    "n04099969",
    "n03376595",
    "n03201208",
    "n04380533",
    "n04404412",
    "n04548280",
    "n02391049",
    "n02129604",
    "n09835506",
    "n02488291",
    "n04285008",
    "n04146614",
    "n03769881",
    "n02835271",
    "n04461696",
    "n04552348",
    "n04273569",
    "n01491361",
]
OFFSETS = [3800] + list(range(127, 25570, 797))


def get(url):
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=2, backoff_factor=1, status_forcelist=[429, 502, 503, 504]
                )
            ),
        )
        r = session.get(url, timeout=35)
        r.raise_for_status()
        return r


def fetch(key):
    path = CACHE / f"{key}.json.gz"
    if path.exists():
        return
    if isinstance(key, str):
        obj = get(
            f"https://huggingface.co/datasets/lixiao20/PartImageNetPP/resolve/{PIN}/json/{key}.json"
        ).json()
        data = {k: obj[k] for k in ("images", "annotations", "categories")}
    else:
        data = []
        result = get(
            f"https://datasets-server.huggingface.co/rows?dataset=1aurent%2FADE20K&config=default&split=train&offset={key}&length=3"
        ).json()
        for item in result["rows"]:
            row = item["row"]
            src = row["image"]["src"]
            if (
                not src.startswith(
                    "https://datasets-server.huggingface.co/cached-assets/"
                )
                or Path(row["filename"]).name != row["filename"]
            ):
                raise ValueError("Unexpected image path")
            if item["truncated_cells"] or f"/{ADE}/" not in src:
                raise ValueError("Incomplete row or changed ADE revision")
            im = cv2.imdecode(np.frombuffer(get(src).content, np.uint8), 0)
            h, w = im.shape
            if (h, w) != (row["image"]["height"], row["image"]["width"]):
                raise ValueError("Preview size differs from annotation")
            thumb = cv2.resize(
                im,
                None,
                fx=192 / max(h, w),
                fy=192 / max(h, w),
                interpolation=cv2.INTER_AREA,
            )
            if not cv2.imwrite(str(CACHE / (row["filename"] + ".png")), thumb):
                raise OSError("Could not cache thumbnail")
            parts = [
                [
                    o["id"],
                    o["name"].split(",")[0],
                    o["parts"]["is_part_of"],
                    o["polygon"]["x"],
                    o["polygon"]["y"],
                ]
                for o in row["objects"]
            ]
            data.append([row["filename"], w, h, parts])
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(data).encode(), compresslevel=2))
    tmp.replace(path)
    print(key, flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        tasks = {key: pool.submit(fetch, key) for key in SYNSETS + OFFSETS}
        for key, task in tasks.items():
            if task.exception():
                print(
                    key,
                    type(task.exception()).__name__,
                    str(task.exception()).split("https:")[0][:105],
                    flush=True,
                )
        if any(task.exception() for task in tasks.values()):
            raise SystemExit(1)
