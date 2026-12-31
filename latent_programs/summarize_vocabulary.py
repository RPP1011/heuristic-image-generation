"""Paired summaries of saved per-photo rate and squared error, no GPU required."""

import numpy as np

from vocabulary import RUN


def summarize(scores, pairs):
    errors = {k: v[:, 1].astype(float) for k, v in scores.items() if k != "ids"}
    rng = np.random.default_rng(2028)
    idx = rng.integers(
        0, len(next(iter(errors.values()))), (2000, len(next(iter(errors.values()))))
    )
    means = {k: v[idx].mean(1) for k, v in errors.items()}
    for a, b in pairs:
        ratio = errors[a].mean() / errors[b].mean()
        ci = np.percentile(10 * np.log10(means[b] / means[a]), [2.5, 97.5])
        print(
            f"{a} over {b}  {-10 * np.log10(ratio):+.5f} dB  {ci}  {(1 - ratio) * 100:+.3f}% MSE reduction  {(errors[a] < errors[b]).mean():.1%} wins"
        )


if __name__ == "__main__":
    a = dict(np.load(RUN / "evolution_scores.npz"))
    a.update(np.load(RUN / "revision_scores.npz"))
    summarize(
        a,
        [
            ("g3", "resize"),
            ("g3", "g0"),
            ("g3", "g1"),
            ("r3", "original"),
            ("r3", "resize_second"),
            ("r3", "resize"),
            ("r3", "g3"),
            ("second_only", "g3"),
        ],
    )
    summarize(dict(np.load(RUN / "reduced_scores.npz")), [("r3", "resize_second")])
