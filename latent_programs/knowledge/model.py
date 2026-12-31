"""Inspectable conditional programs. No language model or image labels at inference."""

import json
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .observations import FIELDS, Event, reserved

NAMES = (
    "frequency",
    "word",
    "previous",
    "history",
    "shared",
    "binding",
    "specialize",
    "ordered",
)
KIND = ("word", "previous", "history", "pair")
MISSING = (-1,) * len(FIELDS)
BASE = 1 << 32


def query(word, previous="", history=MISSING):
    return Event(
        "query", word, previous, tuple(history), MISSING, MISSING, "", 0, 0, 0, 0
    )


def conceal(e):
    """Remove a reserved term from predictors during discovery."""
    return replace(e, previous="") if reserved(e.previous) else e


def counts(keys, y, n):
    k, z = np.unique(keys, return_inverse=True)
    return k, np.bincount(z * n + y, minlength=len(k) * n).reshape(len(k), n)


class Table:
    def __init__(self, n):
        self.keys = np.empty(0, dtype=np.int64)
        self.data = np.zeros((0, n), np.int64)

    def add(self, keys, y):
        new, values = counts(keys, y, self.data.shape[1])
        union = np.union1d(self.keys, new)
        data = np.zeros((len(union), self.data.shape[1]), np.int64)
        data[np.searchsorted(union, self.keys)] = self.data
        data[np.searchsorted(union, new)] += values
        self.keys, self.data = union, data

    def lookup(self, keys):
        if not len(self.keys):
            return np.zeros((len(keys), self.data.shape[1]), np.int64)
        idx = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return self.data[idx] * (self.keys[idx] == keys)[:, None]


def smooth(c, prior, strength):
    return (c + strength * prior) / (c.sum(1, keepdims=True) + strength)


def normalize(p):
    return p / p.sum(1, keepdims=True)


def keys_for(w, p, h):
    return w, p, h, w * BASE + p


class Knowledge:
    """Raw counts are cumulative. Rule selection can be reversed without losing evidence."""

    def __init__(self, program=None):
        self.words = {"": 0}
        self.program = (
            program
            if program is not None
            else {field: [0, 0, 0, 0, 0, 255, 0, 0] for field in FIELDS}
        )
        if set(self.program) != set(FIELDS):
            raise ValueError("incomplete program")
        for q in self.program.values():
            if (
                len(q) != len(NAMES)
                or sum(q) != 255
                or any(type(x) is not int or x < 0 for x in q)
            ):
                raise ValueError("invalid vote weights")
        self.tables = {f: [Table(n) for _ in KIND] for f, n in FIELDS.items()}
        self._cached = lru_cache(maxsize=16384)(self._distribution)
        self.sources = set()
        self.revisions = []
        self._compile()

    def inputs(self, events):
        return (
            np.array([self.words.get(e.word, 0) for e in events], dtype=np.int64),
            np.array([self.words.get(e.previous, 0) for e in events], dtype=np.int64),
            np.array([e.history for e in events], dtype=np.int64).reshape(
                -1, len(FIELDS)
            ),
        )

    def observe(self, events):
        events = list(events)
        if not events:
            raise ValueError("empty evidence")
        ids = {e.source for e in events}
        if ids & self.sources:
            raise ValueError("repeat source, submit the whole source in one batch")
        self.sources.update(ids)
        for e in events:
            for token in (e.word, e.previous):
                self.words.setdefault(token, len(self.words))
        w, p, h = self.inputs(events)
        targets = np.array([e.values for e in events])
        for i, (name, tables) in enumerate(self.tables.items()):
            valid = targets[:, i] >= 0
            for table, k in zip(tables, keys_for(w, p, h[:, i])):
                table.add(k[valid], targets[valid, i])
        self._compile()

    def _compile(self):
        self._cached.cache_clear()
        # A word borrows evidence from others with the same unexpectedly common
        # predecessor. Use positive standardized residuals, never token spelling.
        word, prev, _, pair = self.tables["place"]
        size = len(self.words)
        self.group = np.zeros(size, np.int64)
        left = pair.keys // BASE
        right = pair.keys % BASE
        support = pair.data.sum(1)
        expected = (
            word.lookup(left).sum(1)
            * prev.lookup(right).sum(1)
            / max(1, int(support.sum()))
        )
        score = (support - expected) / np.sqrt(expected + 1)
        for j in np.argsort(score, kind="stable"):
            if right[j] and support[j] >= 3 and score[j] >= 2:
                self.group[left[j]] = right[j]
        self.groups = {}
        self.splits = {}
        self.priors = {}
        for name, (word, _, _, pair) in self.tables.items():
            totals = word.data.sum(0)
            self.priors[name] = (totals + 1) / (totals.sum() + len(totals))
            pooled = np.zeros((size, len(totals)), np.int64)
            np.add.at(pooled, self.group[word.keys], word.data)
            self.groups[name] = pooled
            # Compare the empirical conditional to the word alone. Charge for
            # each occupied extra bin and for identifying the conditioning word.
            ok = (pair.data.sum(1) >= 6) & (pair.keys % BASE != 0)
            c = pair.data[ok]
            keys = pair.keys[ok]
            parent = word.lookup(keys // BASE)
            q = smooth(parent, self.priors[name], 1)
            n = c.sum(1)
            gain = (c * np.log2(np.maximum(c, 1) / n[:, None] / q)).sum(1)
            cost = np.log2(max(2, size)) + 0.5 * np.count_nonzero(c, axis=1) * np.log2(
                n
            )
            self.splits[name] = dict(
                zip(keys[gain > cost].tolist(), (gain - cost)[gain > cost].tolist())
            )

    def revise(self, events):
        """Check surprises against the pre-update program, then merge or specialize."""
        events = list(events)
        before = {f: set(t) for f, t in self.splits.items()}
        prior_groups = self.group.copy()
        audit = {}
        for i, name in enumerate(FIELDS):
            cases = [e for e in events if e.values[i] >= 0]
            if cases:
                loss = np.concatenate(
                    [
                        losses(self.batch(name, batch), [e.values[i] for e in batch])
                        for j in range(0, len(cases), 1024)
                        for batch in [cases[j : j + 1024]]
                    ]
                )
                j = int(np.argmax(loss))
                audit[name] = {
                    "bits": float(loss.mean()),
                    "worst_record": cases[j].record,
                    "source": cases[j].source,
                    "word": cases[j].word,
                    "surprise": float(loss[j]),
                }
        self.observe(events)
        changes = {
            f: {
                "split": sorted(set(t) - before[f]),
                "merged": sorted(before[f] - set(t)),
            }
            for f, t in self.splits.items()
        }
        self.revisions.append(
            {
                "added_events": len(events),
                "sources_total": len(self.sources),
                "reassigned": int(
                    (self.group[: len(prior_groups)] != prior_groups).sum()
                ),
                "changes": changes,
                "before_update": audit,
            }
        )
        return self.revisions[-1]

    def hypothesize(self, field, word, previous="", history=MISSING):
        return dict(
            zip(NAMES, self.hypotheses(field, [query(word, previous, history)])[0])
        )

    def hypotheses(self, field, events):
        i = list(FIELDS).index(field)
        w, p, h = self.inputs(events)
        return self._votes(field, w, p, h[:, i])

    def _votes(self, field, w, p, h):
        keys = keys_for(w, p, h)
        term, prev, hist, pair = [t.lookup(k) for t, k in zip(self.tables[field], keys)]
        prior = np.broadcast_to(self.priors[field], term.shape)
        word = smooth(term, prior, 16)
        left = smooth(prev, prior, 24)
        left[p == 0] = prior[p == 0]
        pair[p == 0] = 0
        anchor = smooth(hist, prior, 40)
        anchor[h < 0] = prior[h < 0]
        peer_counts = self.groups[field][self.group[w]] - term
        peer_counts[self.group[w] == 0] = 0
        shared = smooth(term, smooth(peer_counts, prior, 64), 16)
        bound = normalize(word * anchor / prior)
        special = smooth(pair, bound, 12)
        split = np.isin(keys[-1], list(self.splits[field]))
        special[~split] = bound[~split]
        ordered = normalize(smooth(pair, (word + left) * 0.5, 24) * anchor / prior)
        return np.stack(
            (prior, word, left, anchor, shared, bound, special, ordered), axis=1
        )

    def batch(self, field, events):
        return np.einsum(
            "nbc,b->nc",
            self.hypotheses(field, events),
            np.array(self.program[field]) / 255,
        )

    def predict(self, field, word, previous="", history=MISSING):
        return self._cached(field, word, previous, tuple(history)).copy()

    def _distribution(self, field, word, previous, history):
        return self.batch(field, [query(word, previous, history)])[0]

    def explain(self, field, word, previous="", history=MISSING):
        e = query(word, previous, history)
        votes = self.hypotheses(field, [e])[0]
        w, p, h = self.inputs([e])
        keys = keys_for(w, p, h[:, list(FIELDS).index(field)])
        tables = self.tables[field]
        observed = {
            k: t.lookup(key)[0].tolist() for k, t, key in zip(KIND, tables, keys)
        }
        final = self.batch(field, [e])[0]
        pool = list(self.words)[self.group[w[0]]]
        change_key = int(keys[-1][0])
        changes = [
            {"revision": j, "event": event}
            for j, r in enumerate(self.revisions, 1)
            for event, items in r["changes"][field].items()
            if change_key in items
        ]
        return {
            "history_of_rule": changes,
            "word": word,
            "previous": previous,
            "history": list(history),
            "field": field,
            "support": observed,
            "shared_predecessor": pool or None,
            "split_net_bits": self.splits[field].get(int(keys[-1][0])),
            "program": dict(zip(NAMES, self.program[field])),
            "votes": dict(zip(NAMES, votes.tolist())),
            "distribution": final.tolist(),
            "entropy_bits": float(-final @ np.log2(final)),
            "unknown": not sum(observed["word"]),
        }

    def save(self, path):
        meta = {
            "version": 1,
            "words": list(self.words),
            "sources": sorted(self.sources),
            "revisions": self.revisions,
            "program": self.program,
        }
        arrays = {"meta": np.frombuffer(json.dumps(meta).encode(), np.uint8)}
        for f, tables in self.tables.items():
            for k, t in zip(KIND, tables):
                arrays[f + k + "_keys"] = t.keys
                arrays[f + k] = t.data
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as raw:
            meta = json.loads(raw["meta"].tobytes())
            if meta["version"] != 1:
                raise ValueError("unsupported checkpoint")
            m = cls(meta["program"])
            m.sources = set(meta["sources"])
            m.words = {w: i for i, w in enumerate(meta["words"])}
            m.revisions = meta["revisions"]
            for f, tables in m.tables.items():
                for k, t in zip(KIND, tables):
                    t.keys = raw[f + k + "_keys"]
                    t.data = raw[f + k]
            m._compile()
            return m


def losses(prob, labels):
    return -np.log2(prob[np.arange(len(labels)), np.asarray(labels, dtype=int)])
