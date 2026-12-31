"""Hold evidence constant and remove the learned metric or the word identity."""

import json

import numpy as np

from knowledge.study import nouns

from .evaluate import filters, intervals, means, score, verify
from .model import OUT, Learner, fold, keys, role, signed_field
from .prepare import load, supports


def controls(learner, memory):
    fields = filters(learner, memory, ["full"])
    blind = np.zeros_like(fields["full"])
    equal = blind.copy()
    for r in range(5):
        query = np.array([fold(w) == r for w in memory.names])
        other = np.array([role(r, w) == "calibrate" for w in memory.names]) & (
            learner.initial.n >= 8
        )
        k = keys(memory.sums, memory.n, learner.maps[r])
        # With unit coefficients each direct feature contributes its dot product.
        equal[query] = k[query, 0]
        w = np.asarray(learner.program["folds"][r]["full"], np.float32)
        blind[query] = np.mean([signed_field(t, w) for t in k[other]], axis=0)
    return {**fields, "equal": equal, "blind": blind}


def main():
    verify()
    learner = Learner()
    stages, _ = supports()
    lex = nouns()
    report = {}
    for stage, memory in [("after_8", stages[8]), ("revised", learner.total)]:
        fields = controls(learner, memory)
        report[stage] = {}
        for dataset in ("validation", "external", "video"):
            source, words, x = load(dataset)
            idx = np.array([learner.lookup.get(w, -1) for w in words])
            use = (
                np.array([w in lex for w in words])
                & (idx >= 0)
                & (learner.initial.n[idx] >= 8)
            )
            values = score(x[use], idx[use], fields)
            correct = {k: 0.5 + 0.5 * np.sign(s) for k, s in values.items()}
            wid = np.unique(words[use], return_inverse=True)[1]
            report[stage][dataset] = {
                "accuracy": {
                    k: float(means(v, wid).mean()) for k, v in correct.items()
                },
                "gain": intervals(
                    {k: correct["full"] - v for k, v in correct.items() if k != "full"},
                    source[use],
                    words[use],
                ),
            }
            print(stage, dataset, report[stage][dataset]["accuracy"], flush=True)
    (OUT / "controls.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
