"""Exploratory size calibration on all matched outcomes, after frozen scoring."""

import json

import numpy as np

from .data import ROOT


def measure():
    with np.load(ROOT / "proposals.npz") as a:
        index = {
            (int(i), w): (s, m)
            for i, w, s, m in zip(
                a["ids"],
                a["names"],
                a["scales"],
                np.unpackbits(a["fields"], axis=-1),
                strict=True,
            )
        }
    rows = []
    for i, w, n, _ in json.loads((ROOT / "matches.json").read_bytes()):
        scales, masks = index[i, w]
        goal = np.clip(2 * np.pi * np.exp(2 * scales), 0.004, 0.72)
        rows.append([n / 1024, masks[1].mean(), *goal, masks[-1].mean()])
    x = np.array(rows)
    stats = {
        "columns": [
            "truth",
            "old_outline",
            "constant",
            "raw",
            "exchanged",
            "predicted_area",
            "new_outline",
        ],
        "groups": {},
    }
    for band, lo, hi in [("small", 4, 64), ("medium", 64, 256), ("large", 256, 1021)]:
        sample = x[(x[:, 0] * 1024 >= lo) & (x[:, 0] * 1024 < hi)]
        stats["groups"][band] = {
            "queries": len(sample),
            "median": np.median(sample, axis=0).tolist(),
        }
    return x, stats


def figure(x):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper = "#f8f8f4"
    ink = "#12383b"
    gray = "#496566"
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), dpi=125, facecolor=paper)
    fig.subplots_adjust(top=0.752, bottom=0.225, left=0.076, right=0.975, wspace=0.13)
    fig.text(
        0.025,
        0.91,
        "Gesture estimates miss both ends of the size range",
        size=22,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.026,
        0.84,
        f"Each dot is a word in a fresh photo. The diagonal marks agreement with its annotated area. All {len(x):,} matched queries are included.",
        size=12,
        color=gray,
    )
    for i, (col, title, hue) in enumerate(
        [
            (1, "Previous outline", "#11646a"),
            (5, "Learned area target", "#a84016"),
            (6, "Constrained outline", "#11646a"),
        ]
    ):
        ax = axes[i]
        ax.set_facecolor("white")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ticks = [0.5, 1, 2, 4, 8, 16, 32, 64]
        labels = [f"{v:g}" for v in ticks]
        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels if not i else [""] * len(ticks))
        ax.set_xlim(0.30, 105)
        ax.set_ylim(0.07, 105)
        ax.grid(alpha=0.16)
        ax.set_axisbelow(True)
        ax.scatter(
            x[:, 0] * 100,
            np.maximum(1 / 1024, x[:, col]) * 100,
            alpha=0.14,
            s=11,
            lw=0,
            c=hue,
        )
        ax.plot([0.3, 100], [0.3, 100], ls="--", color=ink, lw=1.15)
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=13, pad=10)
        for item in ax.spines.values():
            item.set_color("#b7c6c6")
        ax.tick_params(colors=gray, labelsize=10, length=0, pad=5)
        if i == 0:
            ax.set_ylabel("Estimate (% of image)", color=gray, labelpad=10, fontsize=12)
    fig.text(
        0.525, 0.13, "Annotated area (% of image)", color=gray, size=12, ha="center"
    )
    fig.text(
        0.026,
        0.04,
        "Both axes use a log scale. Empty estimates are shown at one grid cell. The middle plot shows the size supplied to the graph before it fits an outline.",
        size=10,
        color=gray,
    )
    fig.savefig(ROOT / "size.png")
    plt.close(fig)


if __name__ == "__main__":
    x, stats = measure()
    (ROOT / "size.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(stats)
    figure(x)
