"""Verify first-party cache records and prepare full, uncropped reference views."""

import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = Path("run/semantic_fit")
CACHE = Path("cache/semantic")
ROSTER = json.loads((HERE / "roster.json").read_text())


def load_skill():
    path = (
        HERE.parents[1] / ".agents/skills/latent-reconstruction/scripts/reconstruct.py"
    )
    spec = importlib.util.spec_from_file_location("structural_fit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(folder=None):
    """Reuse verified JPEGs. Fall back to local shards without initiating downloads."""

    ledger = json.loads((HERE / "sources.json").read_text())
    wanted = {str(k) for group in ROSTER.values() for k in group}
    assert set(ledger) == wanted and len(wanted) == sum(map(len, ROSTER.values()))
    CACHE.mkdir(parents=True, exist_ok=True)

    def accept(k, buf):
        if hashlib.sha256(buf).hexdigest() != ledger[k][3]:
            raise ValueError(f"Source hash mismatch for {k}")
        path = CACHE / f"{k}.jpg"
        if not path.exists():
            path.write_bytes(buf)
        wanted.remove(k)

    for k in list(wanted):
        options = [CACHE / f"{k}.jpg"]
        if folder:
            options.extend([folder / f"{k}.jpg", folder / f"{int(k):012d}.jpg"])
        for path in options:
            if path.is_file():
                accept(k, path.read_bytes())
                break
    for shard in sorted({ledger[k][0] for k in wanted}):
        archive = Path(f"cache/knowledge/shard{shard:02d}.parquet")
        if not archive.is_file():
            continue
        import pyarrow.parquet as pq

        for b in pq.ParquetFile(archive).iter_batches(
            32, columns=["image_id", "image.bytes"], use_threads=False
        ):
            for i, k in enumerate(map(str, b.column(0).to_pylist())):
                if k in wanted:
                    accept(k, b.column(1).field("bytes")[i].as_py())
            if not wanted:
                break
    if wanted:
        raise FileNotFoundError(
            f"Supply --folder with these COCO train2017 JPEGs: {sorted(wanted)}"
        )
    print("Verified", len(ledger), "photos. No download required.")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path)
    prepare(cli.parse_args().folder)
