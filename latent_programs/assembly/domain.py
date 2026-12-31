"""Probe the effect of symmetric preprocessing on the rotation cohort."""

import json
from pathlib import Path

import numpy as np

from .capacity import project
from .observe import fields
from .program import WEIGHTS, Vocabulary, points
from .recognize import evaluate
from .rotate_data import trials


def sampled(f, power):
    # points() raises its argument to the fourth power.
    return points(f.astype(float) ** (power / 4))[0][::4]


def run():
    cases = trials(True)
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    a = [fields(t.a) for t in cases]
    b = [fields(t.b) for t in cases]
    raw = [t.b for t in cases]

    def recon(f):
        return model.decode(project(model, f))

    da = list(map(recon, a))
    db = list(map(recon, b))
    aligned = [recon(fields(t.b @ t.rotation.T)) for t in cases]
    results = {}
    for pow_ in (2, 4):

        def samples(fs, power=pow_):
            return [sampled(f, power) for f in fs]

        gallery = samples(a)
        coded = samples(da)
        standard = samples(b)
        pairs = {
            "field_raw": (gallery, raw),
            "field_field": (gallery, standard),
            "learned_raw": (coded, raw),
            "learned_field": (coded, standard),
            "learned_learned": (coded, samples(db)),
            "learned_known": (coded, samples(aligned)),
        }
        for key, (source, target) in pairs.items():
            metric = evaluate(source, target)["methods"]["geometry"]
            results[str(pow_) + "_" + key] = {
                k: metric[k] for k in ["top1", "top5", "ranks"]
            }
            print(pow_, key, metric["top1"], flush=True)
    Path("run/assembly_domain.json").write_text(
        json.dumps(
            {"ids": [c.row for c in cases], "scores": results},
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
