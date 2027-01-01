"""Learn a short disjunction of independently measured context cues."""

import numpy as np


def learn(rows, positive, *, missed_cost=4, complexity=0.4):
    """Pick integer thresholds, minimizing a weighted error plus program length.

    Intended for small pattern inventories. A state is the bitset of accepted
    examples. Programs that cover the same examples can share that state.
    Break length ties in favor of broader support for the weakest cue.
    """
    if not rows or len(rows) != len(positive):
        raise ValueError("Expected nonempty observations with one judgment each")
    if len(set(positive)) < 2:
        raise ValueError("Include positive and negative observations")
    names = list(rows[0])
    if not all(r.keys() == rows[0].keys() for r in rows):
        raise ValueError("Expected the same measurements for each observation")
    data = np.array([[row[name] for name in names] for row in rows])
    if data.dtype.kind not in "biu" or np.any(data < 0):
        raise ValueError("Measurements must be nonnegative counts")
    states = {0: (0, len(rows), [])}
    for index, name in enumerate(names):
        column = data[:, index]
        for value in np.unique(column):
            if not value:
                continue
            active = column >= value
            mask = sum(1 << int(n) for n in np.flatnonzero(active))
            for key, (count, weak, terms) in list(states.items()):
                combined = key | mask
                if combined == key:
                    continue
                state = (
                    count + 1,
                    min(weak, int(active.sum())),
                    terms + [(name, int(value))],
                )
                old = states.get(combined)
                if old is None or (state[0], -state[1]) < (old[0], -old[1]):
                    states[combined] = state
    truth = sum(1 << int(i) for i in np.flatnonzero(positive))

    def cost(mask):
        size, weakest, _ = states[mask]
        missing = (truth & ~mask).bit_count()
        extra = (mask & ~truth).bit_count()
        return missed_cost * missing + extra + complexity * size, -weakest

    return states[min(states, key=cost)][2]
