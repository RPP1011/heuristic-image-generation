"""Predict from original images. The default rule was selected using development scores."""

import argparse, json
from pathlib import Path
from classify import load, predict
from denseval import predict as dense
from jitterval import select, predict as jitter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--view", choices=["selected", "dense", "shift", "original"], default="selected"
    )
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()
    mu, w, post, dictionary = load()
    names = json.load(open("labels.json"))
    weight = json.load(open("density.json"))["weight"]
    view = args.view
    if view == "selected":
        view = "shift" if select() else ("dense" if weight else "original")
    a, b = json.load(open("jitter.json"))["weights"]
    for path in args.images:
        buf = Path(path).read_bytes()
        if view == "shift":
            z = jitter(buf, dictionary, mu, w, post, [1 - a - b, a, b])
        elif view == "dense":
            z = dense(buf, dictionary, mu, w, post, weight)
        else:
            z = predict(buf, (mu, w, post, dictionary))
        print(path)
        for i in z.topk(5).indices.tolist():
            print(i, *names[i], round(float(z[i]), 3))


if __name__ == "__main__":
    main()
