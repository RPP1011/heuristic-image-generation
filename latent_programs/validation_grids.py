"""Encode a fresh validation split on Runpod with the frozen decoder's vocabulary."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from codec import GAIN
from fetch import fetch
from prepare import CACHE, DATA, parquet

BASE = "https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/"
FILES = [
    "val-00000-of-00002-c4f2e391ee4aba11.parquet",
    "val-00001-of-00002-7af5414a3b178949.parquet",
]


def validation():
    import torch

    DATA.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, [(name, BASE + name) for name in FILES]))
    book = torch.tensor(np.load("run/book.npy"), device="cuda")
    cuts = torch.tensor((GAIN[:-1] + GAIN[1:]) / 2, device="cuda")
    ids, labels, gains = [], [], []
    for name in FILES:
        record = parquet(DATA / name)
        ids.extend(record["id"])
        for start in range(0, len(record["id"]), 128):
            image = np.stack(record["x"][start : start + 128])
            y = torch.tensor(image, device="cuda", dtype=torch.float32).mean(-1)
            ac = y.view(len(y), 32, 4, 32, 4).transpose(2, 3).reshape(-1, 32, 32, 16)
            scores = (ac - ac.mean(-1, keepdim=True)) @ book.T / 16
            v, i = scores.max(-1)
            labels.append(i.byte().cpu().numpy())
            gains.append(torch.bucketize(v, cuts, right=True).byte().cpu().numpy())
    assert len(ids) == len(set(ids)) == 4952
    np.savez(
        CACHE / "val_grid.npz", ids=ids, labels=np.vstack(labels), gain=np.vstack(gains)
    )
    print("validation photos", len(ids), torch.cuda.get_device_name())


if __name__ == "__main__":
    validation()
