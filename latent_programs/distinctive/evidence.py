"""Compare an inferred extent with independent observations, conditional on speech."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .data import CACHE, ROOT, SPLITS


def read(split):
    with np.load(CACHE / (split + ".npz")) as f:
        return {k: f[k] for k in f.files}


def evidence(x, y, other_x, other_y):
    # One global vote per reference and one best location *per photo* per patch.
    # A repeated texture in one scene cannot accumulate extra votes.
    whole = other_x @ x
    best = (
        (other_y.reshape(-1, y.shape[1]) @ y.T)
        .reshape(len(other_y), len(y), len(y))
        .max(1)
    )
    return np.column_stack([whole, best])


def average(scores):
    # A soft maximum normalized by observation count. The log transform keeps a
    # single very close neighbor from dominating the sum across patch sites.
    return np.log(np.mean(np.exp(10 * (scores - 1)), axis=0)) / 10 + 1


class Bank:
    def __init__(self):
        base, new = read("fit"), read("lessons")
        self.other = {}
        for group in (base, new):
            words = sorted(set(group["words"].tolist()))
            assert not self.other.keys() & set(words)
            self.other.update(zip(words, words[1:] + words[:1], strict=True))
        self.words = list(self.other)
        self.ids, self.names, self.valid, self.x, self.y = [
            np.concatenate([base[k], new[k]])
            for k in ("ids", "words", "valid", "x", "y")
        ]
        self.idx = {w: np.where((self.names == w) & self.valid)[0] for w in self.words}
        rng = np.random.default_rng(92031)
        # Balance vocabulary frequency in the generic distribution. It stays
        # fixed even when the lesson words are introduced.
        self.background = np.concatenate(
            [
                rng.choice(self.idx[w], min(4, len(self.idx[w])), replace=False)
                for w in self.words[:64]
            ]
        )

    def votes(self, uid, words, x, y):
        # Remove this photo from positive, competing and generic evidence.
        def exclude(a):
            return a[self.ids[a] != uid]

        ref = exclude(self.background)
        rows = [exclude(self.idx[w]) for w in words]
        ids = np.concatenate([ref, *rows])
        sim = evidence(x, y, self.x[ids], self.y[ids])
        null = sim[: len(ref)]
        center = average(null)
        deviation = np.maximum(null.std(0), 0.055)
        result = []
        j = len(ref)
        for pool in rows:
            assert len(pool) > 0
            values = sim[j : j + len(pool)]
            norm = ((average(values) - center) / deviation).clip(-3, 3)
            whole, local = float(norm[0]), float(norm[1:].mean())
            result.append([whole, local, 0.56 * whole + 0.44 * local])
            j += len(pool)
        assert j == len(sim)
        return result


def run(split):
    bank = Bank()
    query = read(split)
    train = split in ("fit", "lessons")
    if split == "lessons":
        assert len(query["words"]) == 128
    groups = defaultdict(set)
    for k, w in zip(query["ids"], query["words"], strict=True):
        groups[k].add(str(w))
    all_votes, actual, swap = [], [], []
    for i, (uid, w, ok, x, y) in enumerate(
        zip(
            query["ids"],
            query["words"],
            query["valid"],
            query["x"],
            query["y"],
            strict=True,
        )
    ):
        # Store only observations to be tested and their prespecified controls.
        keys = (
            [str(w)]
            if train
            else sorted(groups[uid] | {bank.other[a] for a in groups[uid]})
        )
        values = bank.votes(uid, keys, x, y) if ok else np.zeros((len(keys), 3))
        row = np.full((len(bank.words), 3), np.nan, "f")
        row[[bank.words.index(a) for a in keys]] = values
        all_votes.append(row)
        actual.append(bank.words.index(str(w)))
        swap.append(bank.words.index(bank.other[str(w)]))
        if (i + 1) % 1000 == 0:
            print(split, i + 1, flush=True)
    votes = np.stack(all_votes)
    ids = np.arange(len(actual))
    generic = query["g"]
    priority = generic + 1.35 * votes[ids, actual, 2]
    rank = (
        [generic, priority]
        if train
        else [generic, generic + 1.35 * votes[ids, swap, 2], priority]
    )
    output = {k: query[k] for k in ("ids", "words", "valid")}
    if not train:
        output.update(votes=votes, terms=bank.words, swap=swap, actual=actual)
    np.savez_compressed(
        ROOT / (("lessons-evidence" if split == "lessons" else split) + ".npz"),
        **output,
        components=votes[ids, actual],
        rank=np.stack(rank, 1),
    )
    print(split, len(priority), len(np.unique(query["words"])), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as workers:
        list(workers.map(run, ["fit", "lessons", *SPLITS]))
