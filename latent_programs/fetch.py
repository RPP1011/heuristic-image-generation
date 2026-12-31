"""Fetch only training splits. The first two parquet files are useful as a smoke test."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def urls():
    shards = Path("shards.txt").read_text().splitlines()
    coco = [x for x in shards if "datasets/coco/" in x]
    edits = [x for x in shards if "osunlp/" in x]
    for i in range(max(len(coco), len(edits))):
        if i == 0:
            for k in range(4):
                yield (
                    f"ln{k}.jsonl",
                    (
                        "https://storage.googleapis.com/localized-narratives/"
                        f"annotations/coco_train_localized_narratives-{k:05}-of-00004.jsonl"
                    ),
                )
            for name in ["docci_descriptions.jsonlines", "docci_images.tar.gz"]:
                yield name, "https://storage.googleapis.com/docci/data/" + name
        for kind, group in [("coco", coco), ("edit", edits)]:
            if i < len(group):
                yield f"{kind}{i:02}.parquet", group[i]


def fetch(entry):
    import requests

    name, url = entry
    dest = Path("data") / name
    if dest.exists():
        return
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as r:
                if r.status_code != 200:
                    raise ValueError(r.status_code)
                tmp = dest.with_name(name + ".part")
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(2**20):
                        f.write(chunk)
                if "Content-Length" in r.headers and not r.headers.get(
                    "Content-Encoding"
                ):
                    assert tmp.stat().st_size == int(r.headers["Content-Length"])
                tmp.replace(dest)
                print(name, dest.stat().st_size, flush=True)
                return
        except (requests.RequestException, ValueError, AssertionError) as e:
            print(
                name,
                type(e).__name__,
                getattr(e, "args", ())[:1] if isinstance(e, ValueError) else "",
                flush=True,
            )
            time.sleep(2**attempt)
    raise RuntimeError(name)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    with ThreadPoolExecutor(9) as pool:
        list(pool.map(fetch, urls()))
