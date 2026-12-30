"""Count predictions. The earlier experiment is read only for the final paired analysis."""

import numpy as np, json


def counts():
    a = np.load("new_rows.npz")
    y = a["truth"]
    assert (
        len(y) == 50000 and len(np.unique(y)) == 1000 and (np.bincount(y) == 50).all()
    )
    result = {}
    for k in a:
        if k == "truth":
            continue
        p = a[k]
        assert p.shape == (50000, 5) and p.min() >= 0 and p.max() < 1000
        assert (np.diff(np.sort(p, axis=1), axis=1) > 0).all()
        h = p == y[:, None]
        result[k] = [int(h[:, 0].sum()), int(h.any(1).sum())]
    return result


if __name__ == "__main__":
    stats = counts()
    assert stats == json.load(open("scores.json"))
    current = np.load("new_rows.npz")
    reference = np.load("prior_rows.npz")
    y = current["truth"]
    assert np.array_equal(reference["truth"], y)
    new = current["final"][:, 0] == y
    for k, h in [
        ("previous", reference["final"]),
        ("first pass", current["uncalibrated"]),
        ("new", current["final"]),
    ]:
        correct = h == y[:, None]
        old = correct[:, 0]
        gain = int((new & ~old).sum())
        loss = int((old & ~new).sum())
        diff = (gain - loss) / 50000
        err = 1.96 * ((((gain + loss) / 50000) - diff**2) / 50000) ** 0.5
        print(
            k,
            int(old.sum()),
            int(correct.any(1).sum()),
            gain,
            loss,
            round(100 * diff, 3),
            round(100 * err, 3),
        )
