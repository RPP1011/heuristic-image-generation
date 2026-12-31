"""Select a rival using speech and gesture geometry. Do not look at the test RGB."""

import hashlib
from collections import defaultdict
from functools import lru_cache

import numpy as np
import orjson

from contours.support import trace
from knowledge.fetch import digest
from referents.memory import rule
from referents.speech import cues

from .data import CACHE, ROOT
from .observe import Q


def order(target, rival, key):
    return hashlib.sha256(
        f"contrastive-772481/{target}/{rival}/{key}".encode()
    ).digest()


class Bank:
    def __init__(self):
        meta = orjson.loads((ROOT / "index.json").read_bytes())
        assert meta["q"] == Q
        self.vocabulary = set(meta["words"])
        self.joint = lru_cache(maxsize=32768)(self.joint)
        self.permutation = lru_cache(maxsize=32768)(self.permutation)
        self.tokens = {}
        self.events = defaultdict(dict)
        self.totals = {}
        for phase in ("fit", "lessons"):
            src = meta[phase]
            path = CACHE / (phase + ".npz")
            assert digest(path) == src["hash"]
            with np.load(path) as f:
                data = f["events"]
            n = 0
            for uid, (names, events) in src["records"].items():
                assert uid not in self.tokens
                self.tokens[uid] = set(names)
                for w in events:
                    assert (w in self.vocabulary) == (phase == "fit")
                    self.events[w][uid] = data[n]
                    n += 1
            assert n == len(data) == src["count"]
        for w, obs in self.events.items():
            self.totals[w] = np.sum(list(obs.values()), axis=0, dtype="int64")
        self.vocabulary = {k for k in self.vocabulary if len(self.events[k]) >= 3}

    def gestures(self, rows, words):
        result = {}
        for e, cue in cues(rows, self.vocabulary | words):
            xy, weights = trace(e, "fit")
            mean = weights @ xy
            spread = np.sqrt(weights @ np.square(xy - mean).sum(1))
            strength = float(np.clip(cue[0] @ rule(), 0.25, 1.1))
            result[e[0]] = (e, mean, spread, strength)
        return result

    def joint(self, w, v):
        return frozenset(k for k in self.events[w] if v in self.tokens[k])

    def rival(self, uid, w, seen):
        event, center, spread, _ = seen[w]
        n = len(self.events[w]) - int(uid in self.events[w])
        best = None
        for v, (ev, c, r, confidence) in seen.items():
            if v == w or v not in self.vocabulary or event[3:5] == ev[3:5]:
                continue
            gap = np.linalg.norm(c - center)
            if gap < 0.05:
                continue
            # How regularly does the term accompany this word elsewhere?
            joint = len(self.joint(w, v) - {uid})
            count = len(self.events[v]) - int(uid in self.events[v])
            lift = joint / np.sqrt(n * count)
            separation = np.clip((gap - 0.035) / (0.08 + 0.42 * (spread + r)), 0.0, 1.0)
            timing = abs((ev[3] + ev[4] - event[3] - event[4]) / 2)
            val = (
                separation
                * (0.4 + confidence)
                * (0.4 + 0.6 * np.exp(-timing / 8000))
                * (0.055 + lift)
            )
            cand = (float(val), v)
            if best is None or cand > best:
                best = cand
        return best[1] if best else None

    def permutation(self, w, v):
        return sorted(self.events[w], key=lambda k: order(w, v, k))

    def pools(self, uid, w, v):
        """Drop co-mentions only when at least two clean measurements survive."""
        obs = self.events[w]
        n = len(obs) - int(uid in obs)
        assert n >= 2
        co = self.joint(w, v) - {uid} if v is not None else set()
        eligible = 0 < len(co) <= n - 2
        all_obs = self.totals[w] - obs.get(uid, 0)
        total = np.stack([all_obs] * 3)
        if eligible:
            random = [k for k in self.permutation(w, v) if k != uid][: len(co)]
            total[1] -= np.sum([obs[k] for k in random], axis=0, dtype="int64")
            total[2] -= np.sum([obs[k] for k in sorted(co)], axis=0, dtype="int64")
        counts = [n, len(co), len(co) if eligible else 0]
        assert np.array_equal(total[:, 0] // Q, [n, n - counts[2], n - counts[2]])
        return total / Q, counts

    def query(self, uid, w, gestures):
        other = self.rival(uid, w, gestures)
        target, tc = self.pools(uid, w, other)
        if other:
            rival, rc = self.pools(uid, other, w)
        else:
            rival, rc = None, [0, 0, 0]
        return (
            {
                "rival": other,
                "target_counts": tc,
                "rival_counts": rc,
                "eligible": bool(tc[2] or rc[2]),
            },
            target,
            rival,
        )
