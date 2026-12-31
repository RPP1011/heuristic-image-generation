"""Alternative download of the same detector on hosts with slow single streams."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from weights import DET


def main():
    url = f"https://download.openmmlab.com/mmdetection/v2.0/mask2former/{DET}/{DET}_20220504_001756-743b7d99.pth"
    size = 275630991

    def part(i):
        end = min(i + 4194304, size) - 1
        r = requests.get(url, headers={"Range": f"bytes={i}-{end}"}, timeout=120)
        r.raise_for_status()
        if r.headers.get("Content-Range") != f"bytes {i}-{end}/{size}":
            raise ValueError("incorrect range")
        return r.content

    folder = Path("models")
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        model = b"".join(pool.map(part, range(0, size, 4194304)))
    digest = hashlib.sha256(model).hexdigest()
    print(digest)
    if digest != "743b7d99015f1224c6d57fd4b14d04b15cc8ec72ae7ee7831e7c71d8873b7a54":
        raise ValueError("incorrect detector")
    (folder / (DET + ".pth")).write_bytes(model)


if __name__ == "__main__":
    main()
