"""Package exact grayscale renders for the reader and randomized naming checks."""

import json

import numpy as np

from partfirst.plates import FRESH, WORDS, render_sheet

from .pack import CACHE, OUT

PANELS = [(0, 8271), (1, 7439), (3, 9321)]


def order(seed):
    return np.random.default_rng(seed).permutation(FRESH).tolist()


def main():
    names = json.loads((CACHE / "order.json").read_bytes())
    assert names == WORDS
    data = {}
    for key, n in [("original", 1), ("bank", 5), ("scrambled", 4)]:
        shape = (len(names), n, 128, 128) if n > 1 else (len(names), 128, 128)
        data[key] = np.fromfile(CACHE / (key + ".gray"), dtype="u1").reshape(shape)
    np.savez_compressed(CACHE / "renders.npz", words=np.array(names), **data)
    for panel, (index, seed) in enumerate(PANELS):
        for page in range(2):
            ids = range(26 * page, 26 * (page + 1))
            images = [data["bank"][names.index(order(seed)[j]), index] for j in ids]
            render_sheet(images, [str(j + 1) for j in ids], 7).save(
                CACHE / f"page{panel}{page}.png"
            )
    for i in range(4):
        images = data["bank"][i * 16 : (i + 1) * 16].reshape(-1, 128, 128)
        labels = [
            w + " / " + str(j) for w in names[i * 16 : (i + 1) * 16] for j in range(5)
        ]
        render_sheet(images, labels, 5).save(OUT / f"gallery{i + 1}.png")


if __name__ == "__main__":
    main()
