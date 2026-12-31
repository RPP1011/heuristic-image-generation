"""One English action clause, resolved only against the caller's vocabularies."""

import re

from regions import language as nouns

# Past tense and past participle, respectively.
_IRREGULAR = {
    "hold": ("held", "held"),
    "ride": ("rode", "ridden"),
    "sit": ("sat", "sat"),
    "cut": ("cut", "cut"),
    "throw": ("threw", "thrown"),
    "catch": ("caught", "caught"),
    "hit": ("hit", "hit"),
    "lay": ("laid", "laid"),
    "lie": ("lay", "lain"),
    "drink": ("drank", "drunk"),
    "read": ("read", "read"),
    "eat": ("ate", "eaten"),
    "stand": ("stood", "stood"),
    "run": ("ran", "run"),
    "take": ("took", "taken"),
}
_PEOPLE = [
    "man",
    "woman",
    "boy",
    "girl",
    "child",
    "kid",
    "adult",
    "teenager",
    "baby",
    "toddler",
    "athlete",
    "rider",
    "cyclist",
    "surfer",
    "skier",
    "skater",
    "skateboarder",
    "snowboarder",
    "player",
    "pedestrian",
]
_EQUIPMENT = {
    "skateboard": ("skateboard",),
    "snowboard": ("snowboard",),
    "surf": ("surfboard",),
    "ski": ("skis",),
}
# These compound action names include their object. Match the noun separately
# so a determiner and color can intervene, as in "talking on a red phone".
_COMPOUNDS = {
    "talk on phone": {"phone", "cell phone", "telephone", "mobile phone", "smartphone"},
    "work on computer": {"computer", "laptop", "desktop computer", "laptop computer"},
}


def _forms(base):
    double = base in {"sit", "run", "hit", "cut", "stop", "grab", "drop", "swim"}
    stem = base + base[-1] if double else base.removesuffix("e")
    third = base + ("es" if base.endswith(("ch", "sh", "s", "x", "z")) else "s")
    past = stem + "ed"
    if re.search("[^aeiou]y$", base):
        third, past = base[:-1] + "ies", base[:-1] + "ied"
    past, participle = _IRREGULAR.get(base, (past, past))
    gerund = "lying" if base == "lie" else stem + "ing"
    return {base, third, past, participle, gerund}, participle


def _aliases(labels):
    names = {" ".join(nouns._tokens(k)): k for k in labels}
    aliases = {}
    for options, synonyms in [
        (("person", "human"), _PEOPLE),
        (("cell phone", "mobile phone", "smartphone"), ["phone", "telephone"]),
        (("sports ball",), ["ball"]),
        (("laptop",), ["computer"]),
    ]:
        match = next((names[o] for o in options if o in names), None)
        if match:
            aliases.update({s: match for s in synonyms if s not in names})
    return aliases


def _noun(words, labels, aliases):
    found = nouns.parse(" ".join(words), labels + list(aliases))["objects"]
    if len(found) != 1 or found[0]["count"] != 1:
        return None
    label = found[0]["label"]
    return aliases.get(label, label), found[0]["color"]


def parse(text, labels, verbs):
    """Return one grounded action or None for missing or ambiguous arguments.

    Handles a single active clause or a participle followed by 'by'. Only the
    four equipment verbs can imply an omitted object, and only at clause end.
    """
    words = nouns._tokens(text.rstrip(" .!?"))
    if re.search(r"n['’]t\b", text.lower()) or set(words).intersection(
        {"not", "no", "never", "without", "and", "or", ";", ".", "!", "?"}
    ):
        return None
    labels = list(labels)
    aliases = _aliases(labels)
    matches = []
    for verb in dict.fromkeys(verbs):
        parts = nouns._tokens(verb)
        if not parts:
            continue
        key = " ".join(parts)
        base = next((v for v in _EQUIPMENT if key == v + "ing"), parts[0])
        forms, participle = _forms(base)
        if base == "lay":
            forms.update(("lie", "lies", "lying"))
        for i, word in enumerate(words):
            if not i or word not in forms:
                continue
            left, right = words[:i], words[i + 1 :]
            passive = word == participle and right[:1] == ("by",)
            if passive:
                left, right = right[1:], left
            if key in _COMPOUNDS:
                if right[:1] != ("on",):
                    continue
            elif len(parts) > 1:
                if right[: len(parts) - 1] != parts[1:]:
                    continue
                right = right[len(parts) - 1 :]
            actor = _noun(left, labels, aliases)
            if (
                not right
                and base in _EQUIPMENT
                and (
                    left[-1] in {"is", "was", "were", "are", "will"}
                    or _noun(left[-1:], labels, aliases)
                )
            ):
                right = _EQUIPMENT[base]
            obj = _noun(right, labels, aliases)
            if not actor or not obj:
                continue
            obj_name = " ".join(nouns._tokens(obj[0]))
            if key in _COMPOUNDS and obj_name not in _COMPOUNDS[key]:
                continue
            matches.append(
                {
                    "actor": actor[0],
                    "verb": verb,
                    "object": obj[0],
                    "actor_color": actor[1],
                    "object_color": obj[1],
                }
            )
    return matches[0] if len(matches) == 1 else None
