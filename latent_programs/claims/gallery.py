"""Build the 520-scene interactive comparison directly from the pose programs."""

from concurrent.futures import ProcessPoolExecutor

from discovery.review import SET, tasks
from recurrence.studio import encode

from .data import CACHE
from .studio import programs, write


def entry(item):
    _, (_, terms, seed) = item
    return encode(item, programs(" ".join(terms), seed))


def main():
    suite = tasks()
    keys = {(tuple(t), s): k for k, (_, t, s) in suite.items()}
    ids = [
        keys[(w,), s] for w in SET["words"] + list(SET["lessons"]) for s in SET["seeds"]
    ]
    ids.extend(keys[(a, r, b), s] for a, r, b, s in SET["pairs"])
    assert len(ids) == len(set(ids)) == len(suite)
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(entry, [(k, suite[k]) for k in ids], chunksize=5))
    print(write(rows, CACHE))


if __name__ == "__main__":
    main()
