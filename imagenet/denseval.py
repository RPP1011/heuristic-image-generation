"""Evaluate a development-selected denser inference rule using the same frozen classifier."""

import torch as t
import json
import numpy as np
from observe import prefetch, files
from density import scores, load
from photos import read, rectangle, decode
from features import log, encode, variants, sizes
from refine import predict_scores


def predict(buf, d, mu, w, p, a):
    x = t.as_tensor(rectangle(decode(buf), 480).copy(), device="cuda")[None]

    def view(key):
        return scores(encode(x, d, sizes, variants[key]), mu, w)

    z = a * view("dense")
    if a < 1:
        z += (1 - a) * view("mid")
    return predict_scores(z, p)[0]


def run():
    a = json.load(open("density.json"))["weight"]
    if not a:
        log("retained original")
        return
    mu, w, p = load("full")
    d = t.load("code.pt", weights_only=True, map_location="cuda")
    raw = np.load("new_rows.npz")
    out = []
    for i in range(310, 324):
        labels = np.load(f"bank/{i}y.npy")
        mid = scores(t.as_tensor(np.load(f"bank/{i}x.npy")), mu, w) if a < 1 else 0
        z = t.empty((len(labels), 239072), device="cuda", dtype=t.int8)
        seen = np.zeros(len(z), np.int32)
        for ix, img, truth in prefetch(files(i, 480, 18)):
            assert np.array_equal(truth, labels[ix])
            seen[ix] += 1
            x = t.as_tensor(img, device="cuda")
            for j in range(0, len(ix), 8):
                z[ix[j : j + 8]] = encode(x[j : j + 8], d, sizes, variants["dense"])
        assert (seen == 1).all()
        result = predict_scores((1 - a) * mid + a * scores(z, mu, w), p)
        assert result.isfinite().all()
        out.append(result.topk(5).indices.cpu().numpy().astype(np.int16))
        log("dense validation", i)
    pred = np.concatenate(out)
    y = raw["truth"]
    np.savez_compressed("dense_rows.npz", truth=y, final=pred)
    mask = pred == y[:, None]
    log("dense accuracy", int(mask[:, 0].sum()), int(mask.any(1).sum()))
    for j, buf, _ in read(310, set(range(0, 3000, 250))):
        r = predict(buf, d, mu, w, p, a).topk(5).indices.cpu().numpy()
        log("replay", j, bool(np.all(r == pred[j])))
    log("completed")


if __name__ == "__main__":
    run()
