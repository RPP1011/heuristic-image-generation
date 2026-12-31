"""Lossless local storage for the large public COCO narration shards."""

import argparse
import gzip
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

BLOCK = 1 << 20


def compressed(path):
    return path.with_suffix(".jsonl.gz")


def packed(path):
    return (
        re.fullmatch(r"ln[0-3]\.jsonl", path.name) is not None
        and not path.exists()
        and compressed(path).is_file()
    )


def source(path):
    """Byte positions, stream order and digests always refer to the original file."""
    return gzip.open(compressed(path), "rb") if packed(path) else path.open("rb")


def line_at(path, offset):
    if packed(path):
        archive = compressed(path)
        index = archive.with_suffix(".offsets")
        if index.is_file():
            offsets = json.loads(index.read_bytes())
            block, inner = divmod(offset, BLOCK)
            if 0 <= block < len(offsets):
                with archive.open("rb") as raw:
                    raw.seek(offsets[block])
                    with gzip.GzipFile(fileobj=raw, mode="rb") as f:
                        f.read(inner)
                        return f.readline()
    with source(path) as f:
        f.seek(offset)
        return f.readline()


def encode(chunk):
    return gzip.compress(chunk, compresslevel=1, mtime=0)


def compact(path, expected, *, replace=False):
    """Keep the input until the entire compressed stream and offset lookup have passed."""
    archive = compressed(path)
    index = archive.with_suffix(".offsets")
    if not re.fullmatch(r"ln[0-3]\.jsonl", path.name) or path.is_symlink():
        raise ValueError("Expected a regular local COCO narration shard")
    if packed(path):
        with source(path) as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {archive}")
        return
    before = path.stat()
    if archive.is_symlink() or index.is_symlink():
        raise ValueError("Refusing to use a linked copy")
    if not archive.exists() and not index.exists():
        with TemporaryDirectory(dir=path.parent) as d:
            tmp = Path(d) / archive.name
            offsets = []
            original = hashlib.sha256()
            with (
                path.open("rb") as src,
                tmp.open("xb") as f,
                ThreadPoolExecutor(3) as pool,
            ):
                while True:
                    chunks = [src.read(BLOCK) for _ in range(12)]
                    if not chunks[0]:
                        break
                    for chunk in chunks:
                        original.update(chunk)
                    for blob in pool.map(encode, filter(None, chunks)):
                        offsets.append(f.tell())
                        f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            if original.hexdigest() != expected:
                raise ValueError(f"Unexpected input for {path}")
            idx = Path(d) / index.name
            idx.write_text(json.dumps(offsets) + "\n")
            os.link(tmp, archive)
            os.link(idx, index)
    if not archive.is_file() or not index.is_file():
        raise ValueError("Both a compressed shard and its index are required")
    # Verify each gzip member independently, including any interrupted previous run.
    offsets = json.loads(index.read_bytes())
    if (
        not offsets
        or offsets[0] != 0
        or len(offsets) != (before.st_size + BLOCK - 1) // BLOCK
    ):
        raise ValueError("Invalid narration offset table")
    end = archive.stat().st_size
    verified = hashlib.sha256()
    with path.open("rb") as a, archive.open("rb") as b:
        for start, stop in zip(offsets, [*offsets[1:], end], strict=True):
            if not start < stop <= end or stop - start > 2 * BLOCK:
                raise ValueError("Invalid gzip member")
            block = a.read(BLOCK)
            if gzip.decompress(b.read(stop - start)) != block:
                raise ValueError(f"Bad compressed member at {start}")
            verified.update(block)
        if a.read(1) or b.read(1) or verified.hexdigest() != expected:
            raise ValueError(f"Unexpected data for {path}")
    if replace:
        now = path.stat()
        if not os.path.samestat(before, now) or before.st_mtime_ns != now.st_mtime_ns:
            raise ValueError("Input changed during compression")
        path.unlink()
    print(path, before.st_size, archive.stat().st_size, expected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Remove a raw shard after verifying the compressed copy",
    )
    parser.add_argument("indices", nargs="+", type=int, choices=range(4))
    args = parser.parse_args()
    expected = json.loads(Path("run/concepts/manifest.json").read_bytes())["train"][
        "files"
    ]
    for i in args.indices:
        p = Path("cache/knowledge") / f"ln{i}.jsonl"
        compact(p, expected[p.name], replace=args.replace)


if __name__ == "__main__":
    main()
