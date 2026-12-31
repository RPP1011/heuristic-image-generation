"""Original layered intervention, retained solely for replay."""

import numpy as np

from affinity.generate import subject
from backdrops.generate import backdrop
from claims import generate as previous
from contours.generate import draw
from discovery.geometry import scene
from pigments.generate import apply
from recurrence.generate import vocab as load_vocabulary

from .grammar import parse, place


def compile_scene(prompt, seed=23, *, model=previous, lessons=True):
    vocab = load_vocabulary(model.ROOT, lessons)
    names, edges = parse(prompt, vocab)
    rng = np.random.default_rng(seed)
    exposure = rng.uniform(0.95, 1.06)
    tint = rng.normal(0, 0.43, 3)
    groups = []
    contexts = []
    identities = []
    for i, e in enumerate(names):
        modes = vocab[e.noun]
        occurrence = sum(other.noun == e.noun for other in names[:i])
        k, local = draw(e.noun, seed, occurrence, modes)
        g, _, context = subject(modes[k], local, bool(edges), exposure, tint)
        groups.append(g)
        contexts.append(context)
        identities.append(
            {**vars(e), "pose": k, "occurrence": occurrence, "group": i + 1}
        )
    place(groups, names, edges)
    setting = backdrop(contexts, exposure, tint, seed, draw=False)
    z = scene([setting, *groups], 256)
    apply(z, [(v.noun, v.color) for v in names])
    return z, {
        "entities": identities,
        "relations": [[a + 1, r, b + 1] for a, r, b in edges],
    }


def plan(prompt, seed=23, **kwargs):
    return compile_scene(prompt, seed, **kwargs)[0]
