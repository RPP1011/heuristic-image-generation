"""Small deterministic English phrase grammar for caller-supplied region labels.

The parser preserves mention order. No detector, tokenizer model or image data
is needed. Only a single relation between the first two mentions is returned.
"""

import re

_TOKEN = re.compile(r"[0-9]+|[a-z]+|[,;.!?]")
_NUMBERS = {
    word: i
    for i, word in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_TENS = {
    word: i * 10
    for i, word in enumerate(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"],
        2,
    )
}
_NUMBERS.update(
    single=1, lone=1, pair=2, couple=2, both=2, twin=2, trio=3, quartet=4, dozen=12
)
_COLORS = {
    w: w
    for w in [
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "purple",
        "pink",
        "brown",
        "black",
        "white",
        "gray",
        "violet",
        "indigo",
        "turquoise",
        "teal",
        "gold",
        "silver",
        "beige",
        "cyan",
        "magenta",
        "crimson",
        "maroon",
        "navy",
        "olive",
        "coral",
        "lavender",
        "burgundy",
        "ivory",
        "tan",
        "lime",
        "peach",
        "amber",
        "copper",
        "emerald",
        "ochre",
    ]
}
_COLORS.update(
    grey="gray",
    golden="gold",
    silvery="silver",
    reddish="red",
    bluish="blue",
    greenish="green",
    yellowish="yellow",
)
_IRREGULAR = {
    "man": "men",
    "woman": "women",
    "person": "people",
    "child": "children",
    "mouse": "mice",
    "foot": "feet",
    "tooth": "teeth",
    "ox": "oxen",
    "goose": "geese",
    "wolf": "wolves",
    "leaf": "leaves",
    "loaf": "loaves",
    "shelf": "shelves",
    "knife": "knives",
    "wife": "wives",
    "life": "lives",
    "calf": "calves",
    "half": "halves",
    "elf": "elves",
    "cactus": "cacti",
    "fungus": "fungi",
    "axis": "axes",
    "analysis": "analyses",
    "die": "dice",
    "vertebra": "vertebrae",
    "tomato": "tomatoes",
    "potato": "potatoes",
    "hero": "heroes",
}
# Explicit alternate names only apply when the caller supplies a matching label.
_ALIASES = (
    ("airplane", "aeroplane", "plane"),
    ("bicycle", "bike", "pedal cycle"),
    ("car", "automobile", "auto", "motorcar", "motor car"),
    ("motorcycle", "motorbike"),
    ("sofa", "couch", "settee"),
    ("television", "tv", "television set"),
    ("refrigerator", "fridge"),
    ("cell phone", "mobile phone", "cellphone", "smartphone"),
    ("backpack", "rucksack"),
    ("handbag", "purse"),
    ("potted plant", "houseplant", "pot plant"),
    ("mug", "coffee mug"),
    ("teapot", "tea pot"),
    ("sailboat", "sailing boat"),
    ("spectacles", "eyeglasses"),
    ("sneakers", "trainers"),
    ("flashlight", "torch"),
    ("trash can", "garbage can", "dustbin"),
    ("suitcase", "travel case"),
    ("airship", "dirigible"),
    ("person", "human"),
)
_DIRECTIONS = {
    "left": "left",
    "leftward": "left",
    "west": "left",
    "leftmost": "left",
    "right": "right",
    "rightward": "right",
    "east": "right",
    "rightmost": "right",
    "above": "above",
    "over": "above",
    "atop": "above",
    "top": "above",
    "north": "above",
    "higher": "above",
    "below": "below",
    "beneath": "below",
    "under": "below",
    "underneath": "below",
    "south": "below",
    "lower": "below",
    "bottom": "below",
}
_OPPOSITE = {"left": "right", "right": "left", "above": "below", "below": "above"}


def _tokens(text):
    return tuple(_TOKEN.findall(re.sub(r"['’]s\b", "", text.lower())))


def _forms(words):
    """Inflect the final noun, keeping variants for common spelling changes."""
    stem = words[-1]
    forms = {stem, stem + "s"}
    if stem in _IRREGULAR:
        forms.add(_IRREGULAR[stem])
    if stem in _IRREGULAR.values():
        forms.update(k for k, v in _IRREGULAR.items() if v == stem)
    if stem.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(stem + "es")
    if len(stem) > 1 and stem.endswith("y") and stem[-2] not in "aeiou":
        forms.add(stem[:-1] + "ies")
    if stem.endswith("ies") and len(stem) > 3:
        forms.add(stem[:-3] + "y")
    if stem.endswith(("ches", "shes", "xes", "sses", "zes")):
        forms.add(stem[:-2])
    if stem.endswith("s") and not stem.endswith(("ss", "us", "is")):
        forms.add(stem[:-1])
    return {words[:-1] + (w,) for w in forms}


def _lexicon(labels):
    # Literal names outrank inflections and aliases, independent of input order.
    names = {_tokens(label): label for label in labels if _tokens(label)}
    lex = names.copy()
    for words, label in names.items():
        for form in _forms(words):
            lex.setdefault(form, label)
    for nameset in _ALIASES:
        group = [_tokens(n) for n in nameset]
        label = next((names[k] for k in group if k in names), None)
        if label is not None:
            for alt in group:
                for form in _forms(alt):
                    lex.setdefault(form, label)
    return lex


def _mentions(words, labels):
    lex = _lexicon(labels)
    lengths = sorted({len(k) for k in lex}, reverse=True)
    i = 0
    while i < len(words):
        for length in lengths:
            if (
                i + length <= len(words)
                and (label := lex.get(words[i : i + length])) is not None
            ):
                # A color noun immediately followed by another noun acts as a
                # modifier. A literal compound already won by longest match.
                if (
                    length == 1
                    and words[i] in _COLORS
                    and any(words[i + 1 : i + 1 + size] in lex for size in lengths)
                ):
                    i += 1
                    break
                yield i, i + length, label
                i += length
                break
        else:
            i += 1


def _count(prefix):
    for i in range(len(prefix) - 1, -1, -1):
        word = prefix[i]
        if word.isdigit():
            return int(word)
        if word in _TENS:
            return _TENS[word]
        if word in _NUMBERS:
            amount = _NUMBERS[word]
            if i and amount < 10 and prefix[i - 1] in _TENS:
                return _TENS[prefix[i - 1]] + amount
            return amount
    return 1


def _direction(tokens):
    for i, t in enumerate(tokens):
        if t == "right" and tokens[i + 1 : i + 2] in (
            ("above",),
            ("below",),
            ("under",),
            ("over",),
        ):
            continue
        if t in _DIRECTIONS:
            return _DIRECTIONS[t]
    return None


def _relation(words, matches):
    if len(matches) < 2:
        return None
    a, b = matches[:2]
    prefix = words[: a[0]]
    lead = _direction(prefix)
    if lead:
        i = next(i for i, t in enumerate(prefix) if _DIRECTIONS.get(t) == lead)
        # "Below the arch stands a plinth" reverses the relation.
        # "On the left, a plinth ..." instead describes the first mention.
        if "of" in prefix[i + 1 :] or prefix[i] in (
            "below",
            "under",
            "over",
            "above",
            "underneath",
            "beneath",
            "atop",
        ):
            return _OPPOSITE[lead]
        return lead
    middle = words[a[1] : b[0]]
    relation = _direction(middle)
    if relation:
        if "and" in middle and not _direction(middle[: middle.index("and")]):
            return _OPPOSITE[relation]
        return relation
    tail = words[b[1] : matches[2][0] if len(matches) > 2 else len(words)]
    return _OPPOSITE.get(_direction(tail))


def parse(text, labels):
    """Return JSON-compatible mentions and the first object's side relative to the second."""
    words = _tokens(text)
    matches = list(_mentions(words, labels))
    objects = []
    previous = 0
    for i, (start, end, label) in enumerate(matches):
        prefix = words[previous:start]
        # A new noun phrase owns its own modifiers, not the preceding clause's.
        boundary = max(
            (
                j
                for j, w in enumerate(prefix)
                if w in ("and", "or", "with", "a", "an", "the", ";", ".", "!", "?")
            ),
            default=-1,
        )
        prefix = prefix[boundary + 1 :]
        color = next((_COLORS[t] for t in reversed(prefix) if t in _COLORS), None)
        previous = end
        limit = matches[i + 1][0] if i + 1 < len(matches) else len(words)
        post = words[end:limit]
        # Bind an explicit predicate to the preceding noun ("urn painted blue").
        if post and post[0] in ("painted", "colored", "coloured", "in", "is", "are"):
            for j, w in enumerate(post[1:4], 1):
                if w in _COLORS:
                    color = _COLORS[w]
                    previous = end + j + 1
                    break
                if w not in (
                    "painted",
                    "colored",
                    "coloured",
                    "dark",
                    "light",
                    "bright",
                    "pale",
                    "deep",
                    "in",
                ):
                    break
        objects.append({"label": label, "count": _count(prefix), "color": color})
    return {"objects": objects, "relation": _relation(words, matches)}
