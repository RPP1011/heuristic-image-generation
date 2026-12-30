"""Check shifts and zooms only if their development gain exceeds the density gain."""

import torch as t
import numpy as np
import json
from observe import files, prefetch
from features import log
from photos import read, decode, rectangle
from density import scores, load, D
from jitter import encode_one
from refine import predict_scores


def predict(buf, d, mu, w, p, wt):
    x = t.as_tensor(rectangle(decode(buf), 480).copy(), device="cuda")[None]
    z = sum(a * scores(encode_one(x, k, d), mu, w) for k, a in enumerate(wt) if a > 0)
    return predict_scores(z, p)[0]


def select():
    rule = json.load(open("jitter.json"))
    dense = json.load(open("density.json"))
    gain = (max(x[2] for x in rule["trials"]) - rule["trials"][0][2]) / rule["shards"]
    other = (max(x[1] for x in dense["trials"]) - dense["trials"][0][1]) / dense[
        "shards"
    ]
    a, b = rule["weights"]
    return [1 - a - b, a, b] if gain > other and (a or b) else None


def run():
    wt = select()
    if not wt:
        log("kept density")
        return
    mu, w, p = load("full")
    d = t.load("code.pt", weights_only=True, map_location="cuda")
    out = []
    for i in range(310, 324):
        labels = np.load(f"bank/{i}y.npy")
        z = wt[0] * scores(t.as_tensor(np.load(f"bank/{i}x.npy")), mu, w)
        views = {
            k: t.empty((len(labels), D), device="cuda", dtype=t.int8)
            for k in [1, 2]
            if wt[k] > 0
        }
        seen = np.zeros(len(labels), np.int32)
        for ix, img, truth in prefetch(files(i, 480, 18)):
            assert np.array_equal(truth, labels[ix])
            seen[ix] += 1
            x = t.as_tensor(img, device="cuda")
            for j in range(0, len(ix), 16):
                for k, v in views.items():
                    v[ix[j : j + 16]] = encode_one(x[j : j + 16], k, d)
        assert (seen == 1).all()
        for k, v in views.items():
            z += wt[k] * scores(v, mu, w)
        result = predict_scores(z, p)
        assert result.isfinite().all()
        out.append(result.topk(5).indices.cpu().numpy().astype(np.int16))
        log("jitter validation", i)
    pred = np.concatenate(out)
    y = np.load("new_rows.npz")["truth"]
    np.savez_compressed("jitter_rows.npz", truth=y, final=pred)
    mask = pred == y[:, None]
    log("jitter accuracy", int(mask[:, 0].sum()), int(mask.any(1).sum()))
    for j, buf, _ in read(310, set(range(0, 3000, 250))):
        r = predict(buf, d, mu, w, p, wt).topk(5).indices.cpu().numpy()
        log("replay", j, bool(np.all(r == pred[j])))
    log("completed")


if __name__ == "__main__":
    run()
