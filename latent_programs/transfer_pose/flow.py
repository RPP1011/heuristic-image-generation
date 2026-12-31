"""Reuse the fixed optical-flow tracker on new sensor streams."""

from concurrent.futures import ProcessPoolExecutor

from passive.track import track

from .read import DEV, HELD, ROOT

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(track, DEV + HELD, [ROOT] * 8))
