"""Pin the public ShapeNetPart mirror. Keep samples and references local."""

import hashlib
import json
from pathlib import Path

import requests

ROOT = Path("cache/assembly")
BASE = "https://huggingface.co/datasets/larryshaw0079/ShapeNetPart/resolve/005709c8d65118ac332bafcf511a91ff339d57ff/"


def get(file):
    path = ROOT / file
    if not path.exists():
        with requests.get(BASE + file, stream=True, timeout=(15, 100)) as response:
            response.raise_for_status()
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                for chunk in response.iter_content(2**20):
                    stream.write(chunk)
            if "content-length" in response.headers:
                assert tmp.stat().st_size == int(response.headers["content-length"])
            tmp.replace(path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for split in ("train", "val", "test"):
        for ext in (".h5", "_id2file.json"):
            file = split + "0" + ext
            hashes[file] = get(file)
            print(file, hashes[file], flush=True)
    manifest = Path("assembly/hashes.json")
    if manifest.exists():
        assert hashes == json.loads(manifest.read_text())
    else:
        manifest.write_text(json.dumps(hashes, indent=2) + "\n")
