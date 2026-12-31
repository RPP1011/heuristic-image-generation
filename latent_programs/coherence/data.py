"""Fresh RGB and speech only. Stage Parquet transiently in the local cache."""

from pathlib import Path

ROOT = Path("run/coherence")
CACHE = Path("cache/coherence")
FIXED = ROOT / "fixed"
SHARD = 16


def stage():
    from tempfile import TemporaryDirectory

    from knowledge.fetch import get
    from recurrence.data import EARLIER, previews

    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE.resolve()) as work:
        src = get(
            str(Path(work) / "shard16.parquet"),
            Path("shards.txt").read_text().splitlines()[SHARD],
            560 * 1024**2,
        )
        previews(src, CACHE, ROOT, (*EARLIER, "recurrence", "extent", "profiles"))


if __name__ == "__main__":
    stage()
