"""Noun substitution study with cross-term alignment checks using fixed weights."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from planning import intent
from planning.model import Planner
from planning.wordfield import NOUNS, OUT, generate

METHODS = ("original", "root", "guided")


def directions(prototypes):
    residual = prototypes - prototypes.mean(0)
    return residual / np.maximum(1e-8, np.linalg.norm(residual, axis=1, keepdims=True))


def alignment(rows, prototypes):
    """Top-1 and target similarity after centering among words, in balanced batches."""
    keys = directions(prototypes)
    query = directions(rows)
    score = query @ keys.T
    truth = np.tile(np.arange(len(keys)), len(rows) // len(keys))
    correct = score[np.arange(len(score)), truth]
    return {
        "correct": int((score.argmax(1) == truth).sum()),
        "mean_similarity": float(correct.mean()),
        "predicted": score.argmax(1).tolist(),
    }


def plural(word):
    return word + ("es" if word.endswith("s") else "s")


def features(m, terms):
    fields = []
    votes = []
    for w in terms:
        p, found = m.prior.distribution(w)
        assert found == [w] and w.encode() in m.w["intent"]["terms"]
        fields.append((p @ m.prior.layouts.reshape(len(p), -1)).reshape(8, 8, 3))
        doc = intent.plan(m.w["intent"], [w])
        assembly = []
        for n in (8, 16):
            yy, xx = np.indices((n, n))
            prepared = {n: tuple(np.repeat(a, n * n, axis=0) for a in doc[n])}
            assembly.append(
                intent.vote(m.w["intent"], n, prepared, yy.ravel(), xx.ravel())
            )
        votes.append(np.vstack(assembly).ravel())
    return np.stack(fields), np.stack(votes)


def region(values, method):
    if method == "within_row":
        values = values - values.mean(axis=2, keepdims=True)
    if method == "mean_color":
        values = values.mean(axis=(1, 2))
    return values.reshape(len(values), -1)


def report():
    OUT.mkdir(parents=True, exist_ok=True)
    m = Planner()
    proto, choices = features(m, [plural(w) for w in NOUNS])
    sheet = Image.new("RGB", (1250, 1510), "#f4f5f0")
    d = ImageDraw.Draw(sheet)

    def label(x, y, title, size, bold=False):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        d.text((x, y), title, fill="#1e3644", font=font, anchor="lt")

    label(22, 17, "How much do word weights control the generated image?", 28, True)
    label(
        22,
        65,
        "Each pair uses the same random seed. Left is the original planner. Right is the new spatial conditioning.",
        19,
    )
    for seed in range(4):
        label(139 + 279 * seed, 105, f"Seed {seed}   •   original / guided", 16, True)
    data = {k: [] for k in METHODS}
    for seed in range(4):
        for i, word in enumerate(NOUNS):
            prompt = "a " + word
            if not seed:
                label(15, 180 + 136 * i, word, 19, True)
            for j, method in enumerate(METHODS):
                if method == "original":
                    grid, r, _ = m.generate(prompt, seed)
                else:
                    grid, r = generate(m, prompt, seed, guided=method == "guided")
                result = m.decode(grid)
                if j != 1:
                    sheet.paste(
                        result, (139 + 279 * seed + 130 * (j == 2), 132 + 136 * i)
                    )
                ids = np.concatenate([np.ravel(r["splits"][str(n)]) for n in (8, 16)])
                field = np.asarray(result).reshape(8, 16, 8, 16, 3).mean((1, 3))
                data[method].append((field, ids))
    sheet.save(OUT / "sheet.png")
    stats = {}
    for method, obs in data.items():
        root, splits = map(np.stack, zip(*obs, strict=True))
        scores = {
            name: alignment(region(root, name), region(proto, name))
            for name in ("all", "mean_color", "within_row")
        }
        scores["splits"] = alignment(
            np.eye(128, dtype="f")[splits].reshape(len(obs), -1), choices
        )
        scores["seed_spread"] = float(
            root.reshape(4, len(NOUNS), 8, 8, 3).std(axis=0).mean()
        )
        stats[method] = scores
        print(
            method,
            [
                (k, v["correct"] if isinstance(v, dict) else v)
                for k, v in scores.items()
            ],
        )
    result = {
        "singular": NOUNS,
        "plural": [plural(w) for w in NOUNS],
        "seeds": [0, 1, 2, 3],
        "results": stats,
    }
    (OUT / "stats.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    report()
