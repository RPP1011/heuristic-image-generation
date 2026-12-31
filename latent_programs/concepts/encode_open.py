"""Bounded Runpod worker. Encode public RGB photos without keeping raw images."""

import argparse
import hashlib
import io
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode


def one(key):
    if not re.fullmatch(r"[a-f0-9]{16}", key):
        raise ValueError("bad image ID")
    for wait in (0, 2, 5):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(
                "https://open-images-dataset.s3.amazonaws.com/validation/"
                + key
                + ".jpg",
                timeout=12,
            ) as r:
                body = r.read(16 * 1024**2 + 1)
                if len(body) > 16 * 1024**2:
                    return None
            with Image.open(io.BytesIO(body)) as im:
                return np.asarray(
                    im.convert("RGB").resize((128, 128), Image.Resampling.BOX)
                )
        except (OSError, ValueError):
            pass
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids", type=Path)
    p.add_argument("book", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    names = a.ids.read_text().split()
    if not 0 < len(names) <= 1536 or len(set(names)) != len(names):
        raise ValueError("invalid job size")
    book = np.load(a.book, allow_pickle=False)
    keys = []
    grids = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j in range(0, len(names), 32):
            batch = names[j : j + 32]
            selected = [
                (key, img)
                for key, img in zip(batch, pool.map(one, batch))
                if img is not None
            ]
            if not selected:
                break
            ids, images = zip(*selected)
            keys.extend(ids)
            grids.append(encode(np.stack(images), book))
            print(j, len(keys), flush=True)
    if not grids:
        raise ValueError("no images available")
    with a.output.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(
            stream,
            ids=keys,
            grids=np.concatenate(grids),
            book=hashlib.sha256(a.book.read_bytes()).hexdigest(),
        )
    a.output.with_suffix(".part").replace(a.output)
    print(
        "done",
        a.output.stat().st_size,
        hashlib.sha256(a.output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
