"""Fresh RGB and speech only. Stage Parquet transiently in the local cache."""

from pathlib import Path

ROOT = Path("run/extent")
CACHE = Path("cache/extent")
SHAPE = ROOT / "shape"
SHARD = 14


def stage():
    from tempfile import TemporaryDirectory

    from knowledge.fetch import get
    from recurrence.data import EARLIER, previews

    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE.resolve()) as work:
        src = get(
            str(Path(work) / "shard14.parquet"),
            Path("shards.txt").read_text().splitlines()[SHARD],
            560 * 1024**2,
        )
        previews(src, CACHE, ROOT, (*EARLIER, "recurrence"))


if __name__ == "__main__":
    stage()
