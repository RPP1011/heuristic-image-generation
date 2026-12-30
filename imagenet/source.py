"""Source files pinned to the exact shard checksums used in the first run."""

from pathlib import Path
import time, json, urllib.request, hashlib, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor

root = Path("data")
root.mkdir(exist_ok=True)
man = json.load(open(Path(__file__).parent / "manifest.json"))
shards = json.load(open(Path(__file__).parent / "shards.json"))
order = np.random.default_rng(227).permutation(310).tolist()


def file(i):
    return root / f"{i}.parquet"


def fetch(i):
    if file(i).exists():
        return
    path, size = man["files"][i]
    url = "https://huggingface.co/datasets/{}/resolve/{}/{}".format(
        man["repo"], man["revision"], path
    )
    for attempt in range(8):
        try:
            tmp = file(i).with_suffix(".part")
            h = hashlib.sha256()
            with (
                urllib.request.urlopen(url, timeout=70) as response,
                open(tmp, "wb") as f,
            ):
                while b := response.read(1024**2):
                    h.update(b)
                    f.write(b)
            if h.hexdigest() != shards[i][2] or tmp.stat().st_size != size:
                raise ValueError("checksum")
            tmp.replace(file(i))
            print(int(time.time()), i, size, flush=True)
            return
        except Exception as e:
            print("retry", i, type(e).__name__, getattr(e, "code", None), flush=True)
            time.sleep(4 * (attempt + 1))
    raise IOError(i)


def split(i):
    p = np.random.default_rng(i + 610).permutation(shards[i][1])
    return p[128:], p[:80], p[80:128]


if __name__ == "__main__":
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(fetch, order + list(range(310, 324))))
    print("complete")
