"""Decode a prompt and seed using the structural fit and the same editable renderer."""

from functools import lru_cache, partial

from affinity.generate import compose, read_vocabulary
from backdrops.generate import backdrop
from backdrops.generate import vocabulary as earlier
from discovery.generate import parse
from layout.contact import separate
from layout.place import place
from quality.generate import main

from .data import ROOT

__all__ = ["ROOT", "plan", "vocabulary"]


@lru_cache(maxsize=4)
def vocab(root, lessons):
    old = earlier(lessons)
    current = read_vocabulary(root, lessons)
    assert old.keys() == current.keys()
    # Use the unchanged setting for this pose index, even if membership changes.
    return {
        w: [
            (state, prior[1], ids)
            for (state, _, ids), prior in zip(modes, old[w], strict=True)
        ]
        for w, modes in current.items()
    }


def vocabulary(lessons=True):
    return vocab(ROOT, lessons)


def plan(prompt, seed=23, lessons=True, *, corrected=False, root=ROOT):
    terms = vocab(root, lessons)
    z = compose(
        prompt,
        seed,
        terms,
        corrected,
        backdrop=partial(backdrop, seed=seed, draw=False),
    )
    if len(z["groups"]) == 3:
        words, relation = parse(prompt, terms)
        groups = z["groups"][1:]
        place(groups, words, relation, seed, "joint")
        separate(groups, relation)
    return z


if __name__ == "__main__":
    main(plan)
