"""A selection is five bits. The least significant bit selects part zero."""

import numpy as np

SUBSETS = (np.arange(1, 32)[:, None] >> np.arange(5)) & 1


def selected(ids, word):
    if not isinstance(word, (int, np.integer)) or not 1 <= word <= 31:
        raise ValueError("expected a nonempty five-bit selection")
    return ((int(word) >> np.asarray(ids)) & 1).astype(bool)


def transport(word, old_to_new):
    if sorted(old_to_new) != list(range(5)):
        raise ValueError("expected a five-part permutation")
    return sum(
        1 << int(i) for i in np.asarray(old_to_new)[selected(np.arange(5), word)]
    )


def overlap_scores(groups, mask):
    """Enumerate overlap with a supplied region on the same surface."""
    votes = np.bincount(groups[mask], minlength=5)
    extras = np.bincount(groups[~mask], minlength=5)
    return (SUBSETS @ votes) / np.maximum(1, int(mask.sum()) + SUBSETS @ extras)


def expand(groups, bands, index):
    """Approximate an adaptive height group using pieces including the click."""
    scores = overlap_scores(groups, bands == bands[index])
    possible = SUBSETS[:, groups[index]].astype(bool)
    return int(np.where(possible, scores, -1).argmax()) + 1
