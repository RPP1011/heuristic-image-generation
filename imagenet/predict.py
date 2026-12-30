"""The retained non-neural classifier with an incremental spatial correction."""

import argparse, json
from pathlib import Path
import numpy as np
import torch as t
from classify import load
from jitter import encode_one
from photos import decode, rectangle, read
from observe import files, prefetch
from refine import predict_scores
from features import log
from fit_layout import center, unpack
from layout import encode

# Fixed weights from the earlier training-only search.
views = [1 - 0.2 - 0.4, 0.2, 0.4]


def load_models():
    return (
        load(),
        t.load("layout_axes.pt", map_location="cuda", weights_only=True),
        correction(),
    )


def correction():
    data = t.load("layout.pt", map_location="cuda", weights_only=True)
    return data["mu"], unpack(data).half(), data["transfer"]


def evidence(x, model):
    mu, w, post, d = model
    s = 0.0
    for k, weight in enumerate(views):
        v = encode_one(x, k, d)
        z = v.float() - mu
        z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-7)
        s = s + weight * t.mm(z.half(), w, out_dtype=t.float32)
    return s


def decision(raw, control, features, new):
    mu, w, beta = new
    delta = t.mm(center(features, mu), w, out_dtype=t.float32)
    prior = predict_scores(raw, control)
    return prior, prior + beta * delta


def predict(buf, models):
    model, axes, new = models
    img = decode(buf)

    def view(s):
        return t.as_tensor(rectangle(img, s).copy(), device="cuda")[None]

    a = evidence(view(480), model)
    z = encode(view(288), model[-1], axes)
    return decision(a, model[2], z, new)


def cache():
    # Read pixels only. Save the old classifier's raw evidence without scoring any labels.
    Path("base").mkdir(exist_ok=True)
    model = load()
    for i in range(310, 324):
        path = Path("base") / f"{i}.npy"
        if path.exists():
            continue
        from source import shards

        s = t.full((shards[i][1], 1000), t.nan, device="cuda")
        for ix, x, _ in prefetch(files(i, 480, 16)):
            a = t.as_tensor(x, device="cuda")
            for k in range(0, len(ix), 16):
                s[ix[k : k + 16]] = evidence(a[k : k + 16], model)
        assert s.isfinite().all()
        np.save(path, s.cpu().numpy())
        log("cached", i)


def validate():
    from layout import out

    models = load_models()
    model, axes, new = models
    decisions = json.load(open("decisions.json"))
    assert decisions["choice"]["transfer"] == new[-1]
    # The selected update must improve on training holdouts before validation.
    c = json.load(open("confirm.json"))
    if c["selected"][0] <= c["global"][0]:
        raise RuntimeError("No confirmation gain. Retain the original classifier.")
    truth = []
    pred = [[], []]
    for i in range(310, 324):
        raw = t.as_tensor(np.load(f"base/{i}.npy"), device="cuda")
        X = t.as_tensor(np.load(out / f"{i}x.npy"), device="cuda")
        truth.append(np.load(out / f"{i}y.npy"))
        for x, z in zip(X.split(512), raw.split(512)):
            for k, s in enumerate(decision(z, model[2], x, new)):
                assert s.isfinite().all()
                pred[k].append(s.topk(5, 1).indices.cpu().numpy().astype(np.int16))
    y = np.concatenate(truth)
    assert len(y) == 50000 and (np.bincount(y) == 50).all()
    a, b = [np.concatenate(item) for item in pred]
    np.savez_compressed("validation.npz", truth=y, baseline=a, spatial=b)
    for x in [a, b]:
        good = x == y[:, None]
        log("validation", int(good[:, 0].sum()), int(good.any(1).sum()))
    for i, buf, _ in read(310, set(range(0, 3000, 250))):
        z = predict(buf, models)
        log(
            "replay",
            i,
            *[
                bool(np.array_equal(s[0].topk(5).indices.cpu().numpy(), q[i]))
                for s, q in zip(z, [a, b])
            ],
        )
    log("complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", action="store_true")
    p.add_argument("--validate", action="store_true")
    p.add_argument("photos", nargs="*")
    args = p.parse_args()
    if args.cache:
        cache()
    if args.validate:
        validate()
    if args.photos:
        labels = json.load(open("labels.json"))
        models = load_models()
        for path in args.photos:
            old, new = predict(Path(path).read_bytes(), models)
            print(path)
            for val in new[0].topk(5).indices.tolist():
                print(val, *labels[val], round(float(new[0, val]), 4))
