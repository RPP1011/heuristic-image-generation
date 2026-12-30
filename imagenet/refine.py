"""A second development-only search. Freeze the new settings before checking confirmation."""

import json
from pathlib import Path
import torch as t
import numpy as np
from features import log
from condition import terms, normalize
from systemfit import D, split, order, centered
from discriminate import unpack


def adjusted(z, bonus, post, params):
    # Use the original exponent for the likelihood model and its candidate set.
    # Independently vary the exponent on the direct evidence in the last comparison.
    power, alpha, eta = params
    base = normalize(z / post["std"] ** power)
    return base - alpha * post["freq"] + eta * bonus


def predict_scores(z, post):
    _, bonus = terms(z, post, post["top"])
    return adjusted(z, bonus, post, post["choice"])


def hits(a, y):
    pred = a.topk(5, 1).indices == y[:, None]
    return [int(pred[:, 0].sum()), int(pred.any(1).sum())]


def compare(z, y, post, choice, orig, bonus):
    p, a, e = choice
    cases = {
        "original": orig,
        "direct": [p, 0, 0],
        "frequency": [p, a, 0],
        "conditional": [p, 0, e],
        "selected": choice,
    }
    return {k: hits(adjusted(z, bonus, post, v), y) for k, v in cases.items()}


def grid(z, y, post, bonus, orig):
    existing = hits(adjusted(z, bonus, post, orig), y)[0]
    trials = []
    for p in [1.35, 1.3, 1.4, 1.25, 1.45, 1.2, 1.5, 1.1, 1.6, 1.0, 1.75]:
        base = normalize(z / post["std"] ** p)
        for alpha in [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]:
            u = base - alpha * post["freq"]
            for eta in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.65]:
                trials.append(
                    [p, alpha, eta, int(((u + eta * bonus).argmax(1) == y).sum())]
                )
    best = max(trials, key=lambda x: x[-1])
    # Require 38 extra correct answers on 24,800 development images.
    # The cutoff was fixed in advance to ignore very small differences.
    choice = best[:3] if best[3] - existing >= 38 else orig
    return {
        "choice": choice,
        "original": orig,
        "best": best,
        "trials": trials,
        "development": compare(z, y, post, choice, orig, bonus),
    }


def main():
    head = t.load("dev-head.pt", weights_only=True, map_location="cuda")
    post = t.load("dev-post.pt", weights_only=True, map_location="cuda")
    mat = unpack(head).half()
    hold = t.from_file("hold.i8", shared=True, size=39680 * D, dtype=t.int8).view(
        310, 128, D
    )

    def fold(dev):
        sl = slice(0, 80) if dev else slice(80, None)
        labels = np.concatenate(
            [np.load(f"bank/{i}y.npy")[split(i)[1 if dev else 2]] for i in order]
        )
        z = t.cat(
            [
                t.mm(
                    centered(b[:, sl, :].contiguous().view(-1, D).cuda(), head["mean"]),
                    mat,
                    out_dtype=t.float32,
                )
                for b in hold.split(12)
            ]
        )
        _, bonus = terms(z, post, post["top"])
        assert t.isfinite(z).all() and t.isfinite(bonus).all()
        return z, t.as_tensor(labels, device="cuda"), bonus

    orig = [post["power"], post["alpha"], post["eta"]]
    z, y, b = fold(True)
    report = grid(z, y, post, b, orig)
    Path("refined.json").write_text(json.dumps(report, indent=1))
    log("refinement", report["choice"], report["best"], report["development"])
    del z, y, b
    z, y, b = fold(False)
    result = compare(z, y, post, report["choice"], orig, b)
    Path("ablation.json").write_text(json.dumps(result, indent=1))
    log("confirmation components", result)


if __name__ == "__main__":
    main()
