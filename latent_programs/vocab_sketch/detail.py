"""Keep discriminative detail in a recurring stroke inventory."""

import numpy as np

from partfirst.strokes import attach, candidates, poses, prepare, register


def acquire(drawings):
    examples = [prepare(s) for s in drawings]
    agreement, reflected, scores = poses(examples)
    choices = []
    for idx in scores.argsort()[-12:]:
        groups, support = candidates(idx, examples, agreement, reflected)
        count = sum(len(group) >= 2 for group in groups)
        quality = 0.35 * scores[idx] + 0.65 * support
        choices.append((quality, count, int(idx), groups))
    target = max(1, int(np.median([x[1] for x in choices])))

    def objective(row):
        quality, count, _, _ = row
        return quality * (0.72 + 0.28 * min(1, count / target) ** 0.6)

    _, _, anchor, matches = max(choices, key=objective)
    ref = examples[anchor]
    parts = []
    for i, group in enumerate(matches):
        if len(group) < 2:
            continue
        keep = group[:5]
        weights = np.array([q[0] for q in keep])
        aligned = [register(ref[i], q[-1]) for q in keep]
        points = 0.42 * ref[i] + 0.58 * np.average(aligned, axis=0, weights=weights)
        sources = [anchor] + [q[1] for q in keep]
        assert len(set(sources)) == len(sources) >= 3
        parts.append(
            {
                "points": (points + 127.5).clip(0, 255).round(2).tolist(),
                "sources": sources,
                "strokes": [i] + [q[2] for q in keep],
            }
        )
    links = attach(parts, ref)
    return {"parts": parts, "contacts": links, "anchor": anchor}
