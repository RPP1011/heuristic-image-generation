"""Score the reduced version using the same frozen base and the same validation pixels."""

import argparse, json
from pathlib import Path
import torch as t
import numpy as np
from predict import (
    load,
    decode,
    rectangle,
    evidence,
    encode,
    read,
    log,
    predict_scores,
    unpack,
)
from reduced import subset


def prepare():
    state = t.load("reduced.pt", map_location="cuda", weights_only=True)
    return state["mu"], unpack(state).half(), state["transfer"], state["widths"]


def score(raw, p, grid, params):
    mu, w, beta, widths = params
    x = subset(grid).float() - mu
    u = t.cat(
        [z / z.norm(dim=1, keepdim=True).clamp_min(1e-7) for z in x.split(widths, 1)], 1
    ).half()
    return predict_scores(raw, p) + beta * t.mm(u, w, out_dtype=t.float32)


def predict(buf, base, axes, params):
    a = decode(buf)

    def view(s):
        return t.as_tensor(rectangle(a, s).copy(), device="cuda")[None]

    grid = encode(view(288), base[-1], axes)
    return score(evidence(view(480), base), base[2], grid, params)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validate", action="store_true")
    p.add_argument("photos", nargs="*")
    args = p.parse_args()
    cfg = json.load(open("reduced_decision.json"))["choice"]
    if not cfg["advance"]:
        log("skipped")
        return
    base = load()
    params = prepare()
    axes = t.load("layout_axes.pt", map_location="cuda", weights_only=True)
    assert params[2] == cfg["transfer"]
    if args.validate:
        y = []
        indices = []
        for i in range(310, 324):
            raw = t.as_tensor(np.load(f"base/{i}.npy"), device="cuda")
            x = t.as_tensor(np.load(f"spbank/{i}x.npy"), device="cuda")
            y.append(np.load(f"spbank/{i}y.npy"))
            for a, b in zip(raw.split(512), x.split(512)):
                z = score(a, base[2], b, params)
                assert z.isfinite().all()
                indices.append(z.topk(5, 1).indices.cpu().numpy().astype(np.int16))
        y = np.concatenate(y)
        pred = np.concatenate(indices)
        np.savez_compressed("reduced_eval.npz", truth=y, reduced=pred)
        good = pred == y[:, None]
        log("reduced counts", int(good[:, 0].sum()), int(good.any(1).sum()))
        for i, buf, _ in read(310, set(range(0, 3000, 250))):
            s = predict(buf, base, axes, params)
            log(
                "replay",
                i,
                bool(np.array_equal(s[0].topk(5).indices.cpu().numpy(), pred[i])),
            )
        log("complete")
    if args.photos:
        names = json.load(open("labels.json"))
        for file in args.photos:
            z = predict(Path(file).read_bytes(), base, axes, params)[0]
            print(file)
            for i in z.topk(5).indices.tolist():
                print(i, *names[i], round(float(z[i]), 4))


if __name__ == "__main__":
    main()
