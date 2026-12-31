"""From timed words to cues. No term identity enters the mention model."""

import re
from collections import Counter

import numpy as np

from contours.timing import events, narrate

DETERMINERS = {
    "a",
    "an",
    "the",
    "this",
    "that",
    "these",
    "those",
    "his",
    "her",
    "their",
    "its",
    "some",
    "one",
    "two",
    "three",
}
LOCATIVE = {
    "on",
    "in",
    "below",
    "above",
    "over",
    "under",
    "behind",
    "beside",
    "near",
    "at",
    "between",
    "inside",
    "outside",
    "along",
    "across",
    "of",
    "from",
    "with",
    "for",
    "to",
    "by",
    "into",
    "through",
}
VERBS = {
    "is",
    "are",
    "was",
    "were",
    "has",
    "have",
    "be",
    "can",
    "there",
    "looks",
    "appears",
}
CONNECT = {"and", "or", "also", "but", "as"}
FUNCTION = DETERMINERS | LOCATIVE | VERBS | CONNECT
COLUMNS = [
    "priority",
    "first",
    "repeats",
    "duration",
    "after_determiner",
    "within_three",
    "after_relation",
    "after_and",
    "before_relation",
    "before_verb",
    "before_and",
    "punctuation",
    "other_content",
    "pause",
    "bias",
]


def tokens(record):
    seq = []
    for token, a, b in record[0]:
        parts = re.findall(r"[a-z]{2,}|[,.?!;:]|\ba\b", token)
        for w in parts:
            if len(w) == 1 and w != "a":
                if seq:
                    seq[-1][-1] = True
            else:
                seq.append([w, a, b, False])
    return seq


def context(record, event):
    w, priority, _, a, b, points = event
    seq = tokens(record)
    i = next(
        i for i, (word, s, t, _) in enumerate(seq) if word == w and a == s and b == t
    )
    left = seq[i - 1][0] if i else ""
    heads = sum(r[0] in DETERMINERS for r in seq[max(0, i - 3) : i])
    right = seq[i + 1][0] if i + 1 < len(seq) else ""
    punct = seq[i][3]
    gap = seq[i + 1][1] - b if right else 900
    n = sum(r[0] == w for r in seq)
    x = np.array(
        [
            priority,
            np.exp(-i / 13),
            np.log(n),
            np.log1p((b - a) / 350),
            left in DETERMINERS,
            heads > 0,
            left in LOCATIVE,
            left in CONNECT,
            right in LOCATIVE,
            right in VERBS,
            right in CONNECT,
            punct,
            bool(right and not punct and right not in FUNCTION),
            np.clip(gap / 900, 0, 1),
            1.0,
        ],
        float,
    )
    assert len(x) == len(COLUMNS) and np.isfinite(x).all()
    # Other content words with timed speech receive a vote for their
    # own location. Avoid a neighboring token from this same time slice.
    other = []
    for word, s, t, _ in seq:
        delta = ((s + t) - (a + b)) / 2
        if word in FUNCTION or word == w or t <= s or not 750 < abs(delta) < 6400:
            continue
        idx = points[:, 0].searchsorted((s + t) / 2 - 150)
        j = min(idx, len(points) - 1)
        if abs(points[j, 0] - ((s + t) / 2 - 150)) < 480:
            other.append([*points[j, 1:3], 1 - abs(delta) / 8500])
    return x, np.array(other, float).reshape(-1, 3)


def cues(rows, allowed):
    candidates = list(events(rows, allowed))
    if not candidates:
        return
    paths = [narrate(record)[1] for record in rows] if len(rows) > 1 else []
    for e in candidates:
        record = rows[0]
        if paths:
            record = next(
                r
                for p, r in zip(paths, rows, strict=True)
                if np.array_equal(p, e[-1])
                and any(
                    t[0] == e[0] and t[1] == e[3] and t[2] == e[4] for t in tokens(r)
                )
            )
        yield e, context(record, e)


def training(rows, allowed):
    per_record = [list(cues([row], allowed)) for row in rows]
    counts = Counter(e[0] for record in per_record for e, _ in record)
    return np.array(
        [
            [*cue[0], float(counts[e[0]] > 1)]
            for record in per_record
            for e, cue in record
        ]
    )
