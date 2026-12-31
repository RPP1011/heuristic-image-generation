"""Score new trajectory hypotheses on old development clips only."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

from motion.source import scenes

from .corpus import OUT
from .temporal import edit_report, evaluate, write


def main():
    dest = OUT / "development"
    dest.mkdir(exist_ok=True)
    by = {}
    seg = {}
    result = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k in (24, 25):
            batch = list(scenes("test", k, True))
            for s in batch:
                seg[str(s["id"])] = s["seg"]
            for key, rows, choices in pool.map(
                partial(evaluate, development=True), batch
            ):
                by[key] = choices
                result.extend(rows)
    write(result, edit_report(by, seg, dest), dest)


if __name__ == "__main__":
    main()
