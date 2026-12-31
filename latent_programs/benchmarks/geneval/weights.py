"""Populate the two caches used by the unchanged GenEval evaluator."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

DET = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"
CLIP = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"


def get(job):
    url, dest, expected = job
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_suffix(".part")
    digest = hashlib.sha256()
    with urlopen(url, timeout=120) as response, part.open("wb") as out:
        for buf in iter(lambda: response.read(1048576), b""):
            digest.update(buf)
            out.write(buf)
    print(dest, digest.hexdigest(), flush=True)
    if digest.hexdigest() != expected:
        raise ValueError("wrong checkpoint digest")
    part.replace(dest)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                get,
                [
                    (
                        f"https://download.openmmlab.com/mmdetection/v2.0/mask2former/{DET}/{DET}_20220504_001756-743b7d99.pth",
                        Path("models") / (DET + ".pth"),
                        "743b7d99015f1224c6d57fd4b14d04b15cc8ec72ae7ee7831e7c71d8873b7a54",
                    ),
                    (
                        f"https://openaipublic.azureedge.net/clip/models/{CLIP}/ViT-L-14.pt",
                        Path.home() / ".cache/clip/ViT-L-14.pt",
                        CLIP,
                    ),
                ],
            )
        )
