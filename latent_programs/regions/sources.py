"""Fetch COCO train images and the official instance annotation archive."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch import fetch, urls

ZIP = "annotations_trainval2017.zip"


def download():
    Path("data").mkdir(exist_ok=True)
    jobs = [(ZIP, "https://s3.amazonaws.com/images.cocodataset.org/annotations/" + ZIP)]
    jobs.extend(t for t in urls() if t[0].startswith("coco"))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))
    print("annotations", hashlib.sha256((Path("data") / ZIP).read_bytes()).hexdigest())


if __name__ == "__main__":
    download()
