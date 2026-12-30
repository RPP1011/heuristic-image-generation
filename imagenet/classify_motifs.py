"""Frozen multiscale pattern classifier and order intervention."""

import json, sys
import numpy as np
import torch as t
from motifs import descriptor, load, representations, fisher, root, log
from predict import evidence
from classify import load as earlier
from compare_reduced import prepare, predict_scores
from photos import read, decode, rectangle
from fit_layout import unpack


def models():
    choices = json.load(open("motif_choice.json"))
    params = load("motif_weights")
    return (
        earlier(),
        prepare(),
        load("layout_axes"),
        load("motifs"),
        params["mu"],
        unpack(params).half(),
        choices["transfer"],
    )


def score(raw, p, grid, params):
    mu, w, beta, widths = params
    # descriptor() already drops the unordered block.
    assert grid.shape[1] == sum(widths) == len(mu)
    x = grid.float() - mu
    u = t.cat(
        [z / z.norm(dim=1, keepdim=True).clamp_min(1e-7) for z in x.split(widths, 1)], 1
    ).half()
    return predict_scores(raw, p) + beta * t.mm(u, w, out_dtype=t.float32)


def decide(raw, pair, motif, state):
    base, prior, _, _, mean, w, beta = state
    a = score(raw, base[2], pair, prior)
    x = motif.float() - mean
    x = (x / x.norm(dim=1, keepdim=True).clamp_min(1e-7)).half()
    extra = t.mm(x, w, out_dtype=t.float32)
    return a, a + beta * extra


def single(buf, state, explain=False):
    base, prior, axes, m, mu, w, beta = state
    im = decode(buf)

    def view(s):
        return t.as_tensor(rectangle(im, s).copy(), device="cuda")[None]

    raw = evidence(view(480), base)
    pair, cells = descriptor(view(288), base[3], axes)
    _, v = representations(cells, m)
    fx, responsibility = fisher(v, m["motif"], True)
    a, b = decide(raw, pair, fx, state)
    if explain:
        lab = int(b[0].argmax())
        runner = int(b[0].topk(2).indices[1])
        feat = fx.float() - mu
        feat = (feat / feat.norm().clamp_min(1e-7)).half().float().flatten()
        per = (
            (beta * feat * (w[:, lab].float() - w[:, runner].float()))
            .view(-1, 193)
            .sum(1)
        )
        assert (
            abs(
                float(
                    per.sum() - (b[0, lab] - a[0, lab]) + (b[0, runner] - a[0, runner])
                )
            )
            < 0.002
        )
        print("Template contributions to the top-two margin", lab, runner)
        for k in per.abs().topk(6).indices.tolist():
            z = responsibility[0, :, k]
            from motifs import indices

            ix, rad = indices()
            j = int(z.argmax()) % 200
            loc = divmod(int(ix[j, 4]), 12)
            print(
                "template",
                k,
                "margin",
                round(float(per[k]), 5),
                "strongest grid match",
                loc,
                "spacing",
                int(rad[j]),
            )
    return a, b


def validate():
    state = models()
    truth = []
    out = [[], []]
    for i in range(310, 324):
        raw = t.as_tensor(np.load(f"base/{i}.npy"), device="cuda")
        pair = t.as_tensor(np.load(root / f"{i}pair.npy"), device="cuda")
        fx = t.as_tensor(np.load(root / f"{i}motif.npy"), device="cuda")
        for x, y, z in zip(raw.split(512), pair.split(512), fx.split(512)):
            for k, a in enumerate(decide(x, y, z, state)):
                assert a.isfinite().all()
                out[k].append(a.topk(5, 1).indices.cpu().numpy().astype(np.int16))
        truth.append(np.load(root / f"{i}y.npy"))
    y = np.concatenate(truth)
    a, b = [np.concatenate(items) for items in out]
    assert len(y) == 50000 and (np.bincount(y) == 50).all()
    np.savez_compressed("motif_validation.npz", truth=y, baseline=a, arrangements=b)
    for pred in (a, b):
        h = pred == y[:, None]
        log("validation", int(h[:, 0].sum()), int(h.any(1).sum()))
    for j, buf, _ in read(310, set(range(0, 3000, 250))):
        z = single(buf, state, j == 0)
        log(
            "replay",
            j,
            *[
                bool(np.array_equal(q[0].topk(5).indices.cpu().numpy(), p[j]))
                for p, q in zip([a, b], z)
            ],
        )
    log("complete")


if __name__ == "__main__":
    if "--validate" in sys.argv:
        validate()
    else:
        state = models()
        labels = json.load(open("labels.json"))
        for path in sys.argv[1:]:
            if path == "--explain":
                continue
            from pathlib import Path

            print(path)
            old, pred = single(Path(path).read_bytes(), state, "--explain" in sys.argv)
            for lab in pred[0].topk(5).indices.tolist():
                print(lab, *labels[lab], round(float(pred[0, lab]), 4))
