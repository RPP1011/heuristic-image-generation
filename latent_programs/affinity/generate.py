"""Sample correlated materials and expose each actual region in the scene program."""

from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from contours.focus import defocus
from contours.generate import draw, environment, realize
from discovery.generate import parse
from discovery.geometry import check, scene
from quality.generate import main, place

ROOT = Path("run/affinity")


@lru_cache(maxsize=8)
def read_vocabulary(root, lessons):
    vocab = defaultdict(list)
    for phase in ["base", "lessons"] if lessons else ["base"]:
        with np.load(root / (phase + ".npz")) as f:
            if set(f["words"]) & vocab.keys():
                raise ValueError("Duplicate vocabulary")
            for name, state, context, ids in zip(
                f["words"], f["params"], f["contexts"], f["bindings"], strict=True
            ):
                vocab[str(name)].append((state, context, ids))
    return dict(vocab)


def vocabulary(lessons=True):
    return read_vocabulary(ROOT, lessons)


def subject(mode, rng, pair, exposure, tint):
    state, context, ids = mode
    group, extent = realize(state, rng, pair, exposure, tint)
    visible = state[..., 7] > 0
    labels = ids[visible]
    if not labels.min():
        raise ValueError("Unbound foreground")
    group["regions"] = labels.tolist()
    # A region draws one shared brightness fluctuation, scaled by
    # cross-view uncertainty. Each affected RGB value is explicit in z.
    sums = np.bincount(labels, weights=state[..., 8][visible])
    amount = sums / np.maximum(np.bincount(labels), 1)
    shifts = (
        np.rint(rng.normal(size=len(amount)) * amount * 0.052).clip(-3, 3).astype(int)
    )
    for p, region in zip(group["parts"], group["regions"], strict=True):
        delta = int(shifts[region])
        if delta:
            p["rgb"] = [max(0, min(31, v + delta)) for v in p["rgb"]]
    return group, extent, context


def compose(prompt, seed, vocab, corrected, *, backdrop=None):
    words, relation = parse(prompt, vocab)
    rng = np.random.default_rng(seed)
    exposure = rng.uniform(0.95, 1.06)
    tint = rng.normal(0, 0.43, 3)
    groups, sizes, contexts = [], [], []
    for i, word in enumerate(words):
        modes = vocab[word]
        index, local = draw(word, seed, words[:i].count(word), modes)
        group, extent, ctx = subject(
            modes[index], local, bool(relation), exposure, tint
        )
        groups.append(group)
        sizes.append(extent)
        contexts.append(ctx)
    place(groups, sizes, relation, rng)
    context = (
        defocus(environment(contexts, exposure, tint))
        if backdrop is None
        else backdrop(contexts, exposure, tint)
    )
    z = scene([context, *groups], 256)
    if corrected:
        z["readout"] = "phase5"
    return z


def plan(prompt, seed=23, lessons=True, *, corrected=False):
    return compose(prompt, seed, vocabulary(lessons), corrected)


def translate(z, group, index, dx, dy):
    """Move all members of a selected cell's region in local parent coordinates."""
    out = deepcopy(z)
    g = out["groups"][group]
    if "regions" not in g:
        raise ValueError("Choose a subject with region bindings")
    label = g["regions"][index]
    for part, k in zip(g["parts"], g["regions"], strict=True):
        if k == label:
            part["x"] = check(part["x"] + check(dx))
            part["y"] = check(part["y"] + check(dy))
    return out


if __name__ == "__main__":
    main(plan)
