"""Local English relation cues for caption counts and layout prompts.

Edges are adjacent mention pairs, never transitive facts. An empty bridge
means no usable connecting phrase. This parser cannot resolve pronouns,
long-range attachment, or distinguish all spatial and figurative uses.
"""

from itertools import pairwise

from regions.language import (
    _COLORS,
    _DIRECTIONS,
    _NUMBERS,
    _OPPOSITE,
    _TENS,
    _lexicon,
    _tokens,
)

_STOPS = frozenset(".;!?")
_NEGATIVE = frozenset(
    ("no", "not", "never", "neither", "nor", "without", "t")
)  # isn't -> isn t
_SKIP = (
    _COLORS.keys()
    | _NUMBERS.keys()
    | _TENS.keys()
    | set(
        _tokens(
            """a an the this that these those his her its their my your some several
        many few another other is are was were be been being very large big small
        tiny little tall short long young old bright pale dark light deep colored
        coloured ,"""
        )
    )
)
_INVERSE = {**_OPPOSITE, "beside": "beside"}


def _clean(words):
    return tuple(
        w
        for i, w in enumerate(words)
        if w not in _SKIP
        and not w.isdigit()
        and not (
            w == "and"
            and i > 0
            and i + 1 < len(words)
            and words[i - 1] in _COLORS
            and words[i + 1] in _COLORS
        )
    )


def _direction(words):
    for k, word in enumerate(words):
        following = words[k + 1] if k + 1 < len(words) else ""
        if word in ("beside", "alongside") or (
            word in ("next", "adjacent") and following == "to"
        ):
            return "beside"
        if word in ("right", "left") and following not in ("", "of", "side", "and"):
            continue  # e.g. right above, right next to, left hand
        if word in ("top", "bottom") and following != "of":
            continue
        if word in _DIRECTIONS:
            return _DIRECTIONS[word]
    return None


def _edge(before, middle, after):
    if _NEGATIVE.intersection(middle) or "or" in middle:
        return "", None
    # A fronted relation describes the *second* subject ("below A is B"),
    # while a side assignment ("on the left, A ...") describes the first.
    if before and not _NEGATIVE.intersection(before):
        lead = _clean(before)
        side = _direction(lead)
        if side:
            reverse = "of" in lead or side in ("above", "below", "beside")
            return "", _INVERSE[side] if reverse else side
    words = _clean(middle)
    if "and" in words:
        k = words.index("and")
        side = _direction(words[:k])
        if side:
            return " ".join(words[:k]), side
        # "A and to its left B". Do not treat a plain list as a verb.
        side = _direction(words[k + 1 :])
        if side:
            return "", _INVERSE[side]
        words = ()
    if not words and after and not _NEGATIVE.intersection(after):
        tail = _clean(after)
        side = _direction(tail) if tail and tail[-1] in _DIRECTIONS else None
        return "", _INVERSE.get(side)
    return " ".join(words), _direction(words)


class Reader:
    """Cache the region lexicon, including inflections and multiword aliases."""

    def __init__(self, labels):
        self.lex = _lexicon(labels)
        self.lengths = sorted({len(key) for key in self.lex}, reverse=True)
        self.starts = {key[0] for key in self.lex}

    def _mentions(self, words):
        # Mirror regions.language._mentions without rebuilding the lexicon.
        i = 0
        while i < len(words):
            if words[i] in self.starts:
                for n in self.lengths:
                    if i + n > len(words):
                        continue
                    label = self.lex.get(words[i : i + n])
                    if label is not None:
                        if not (
                            n == 1
                            and words[i] in _COLORS
                            and any(
                                words[i + 1 : i + 1 + m] in self.lex
                                for m in self.lengths
                            )
                        ):
                            yield i, i + n, label
                        i += n - 1
                        break
            i += 1

    def read(self, text):
        objects, edges = [], []
        words = _tokens(text)
        start = 0
        for end in [i for i, w in enumerate(words) if w in _STOPS] + [len(words)]:
            if start == end:
                start = end + 1
                continue
            clause = words[start:end]
            start = end + 1
            matches = list(self._mentions(clause))
            offset = len(objects)
            objects.extend(m[2] for m in matches)
            for k, (a, b) in enumerate(pairwise(matches)):
                before = clause[: a[0]] if k == 0 else ()
                after = clause[b[1] :] if k + 2 == len(matches) else ()
                bridge, hard = _edge(before, clause[a[1] : b[0]], after)
                i = offset + k
                edges.append({"i": i, "j": i + 1, "bridge": bridge, "hard": hard})
        return objects, edges
