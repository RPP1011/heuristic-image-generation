"""Resolve a small text vocabulary into observable, repeatable scene choices."""

import random
import re

COLORS = {
    "red": "cc4132",
    "blue": "22629a",
    "yellow": "f0ac36",
    "green": "178474",
    "orange": "e67028",
    "black": "263544",
    "white": "fff5d1",
    "teal": "14878b",
}
TIMES = {
    "sunset": r"sunset|dusk|evening",
    "night": r"night|nighttime|midnight|moonlit|moonlight",
    "day": r"day|daytime|noon|midday|sunny",
    "dawn": r"sunrise|dawn|morning",
}
NUMBERS = dict(
    zip(["no", "one", "two", "three", "four", "five"], range(6), strict=True)
)
NUMBERS.update(a=1, an=1)
TITLE = re.compile(
    r"""\b(?:titled|called|reading|saying|named)\s+["“'‘]([^"”’']+)["”'’]""",
    re.IGNORECASE,
)


def stream(seed, purpose):
    # An edit to the bird count should not resample the coastline.
    return random.Random(f"postcard/{seed}/{purpose}")


def parse(prompt):
    """Read explicit information only. Keep unsupported words visible to callers."""
    if len(TITLE.findall(prompt)) > 1:
        raise ValueError("Use one quoted title")
    title = TITLE.search(prompt)
    s = TITLE.sub("", prompt).lower()
    facts = {}
    if title:
        facts["title"] = title[1]
    found = [k for k, t in TIMES.items() if re.search(rf"\b(?:{t})\b", s)]
    if len(found) > 1:
        raise ValueError("Choose one time of day")
    if found:
        facts["time"] = found[0]
    nouns = r"lighthouses?|cottages?|sailboats?|boats?|gulls?|seagulls?|birds?"
    color = "|".join(COLORS)
    number = "|".join(NUMBERS)
    pattern = (
        rf"\b(?:(?P<count>{number}|\d+)\s+)?"
        rf"(?:(?P<color>{color})(?:[- ]striped)?\s+)?(?P<noun>{nouns})\b"
        r"(?:\s+(?:on|to|at)\s+(?:the\s+)?(?P<side>left|right)\b)?"
    )
    seen = set()
    for m in re.finditer(pattern, s):
        noun = m["noun"].removesuffix("s")
        role = (
            "boats"
            if noun in ("boat", "sailboat")
            else "gulls"
            if noun in ("gull", "seagull", "bird")
            else "landmark"
        )
        if role in seen:
            raise ValueError(f"Use one phrase for {role}")
        seen.add(role)
        count = m["count"]
        n = int(count) if count and count.isdecimal() else NUMBERS.get(count)
        if role == "landmark":
            if n not in (None, 1) or m["noun"].endswith("s"):
                raise ValueError("One lighthouse or cottage is supported")
            facts[role] = noun
        else:
            if n is None and not m["noun"].endswith("s"):
                n = 1
            if n is not None:
                limit = 3 if role == "boats" else 5
                if n > limit:
                    raise ValueError(f"Maximum {limit} {role}")
                facts[role] = n
            else:
                facts[role + "_plural"] = True
        for field in ["color", "side"]:
            if m[field]:
                facts[role + "_" + field] = m[field]
    if not seen:
        raise ValueError("Name a lighthouse, cottage, sailboat or gull")
    if (
        facts.get("landmark_side")
        and facts.get("boats") != 0
        and facts["landmark_side"] == facts.get("boats_side")
    ):
        raise ValueError("This composition needs open water opposite the headland")
    remaining = re.sub(pattern, " ", s)
    for t in TIMES.values():
        remaining = re.sub(rf"\b(?:{t})\b", " ", remaining)
    fillers = {
        "a",
        "an",
        "the",
        "and",
        "vintage",
        "coastal",
        "poster",
        "travel",
        "retro",
        "screen",
        "print",
        "by",
        "at",
        "in",
        "over",
        "with",
        "sea",
        "ocean",
        "sky",
        "above",
        "overhead",
        "water",
        "of",
        "art",
        "seaside",
        "on",
    }
    return facts, [w for w in re.findall(r"[\w-]+", remaining) if w not in fillers]


def plan(prompt, seed):
    facts, unparsed = parse(prompt)
    r = stream(seed, "composition")
    flip = {"right": "left", "left": "right"}
    defaults = {
        "time": "sunset",
        "title": "",
        "landmark": "lighthouse",
        "landmark_color": "red",
        "boats": 2 if facts.get("boats_plural") else 0,
        "gulls": 3 if facts.get("gulls_plural") else 0,
        "boats_color": "white",
        "gulls_color": "black",
    }
    if "boats_side" in facts:
        defaults["landmark_side"] = flip[facts["boats_side"]]
    else:
        defaults["landmark_side"] = r.choice(["left", "right"])
    chosen = {**defaults, **facts}
    side = chosen["landmark_side"]
    chosen["boats_side"] = flip[side]
    if "boats_side" not in facts:
        defaults["boats_side"] = chosen["boats_side"]
    right = side == "right"

    def x(u):
        return round(u if right else 256 - u, 1)

    horizon = r.randint(143, 161)
    foot = horizon - r.randint(0, 9)
    top = r.randint(60, 79) if chosen["title"] else r.randint(37, 68)
    scale = round((foot - top) / 90, 3)
    if chosen["landmark"] == "cottage":
        scale = round(r.uniform(1.55, 1.94), 3)
    land_x = r.randint(178, 194)
    head = r.randint(124, 145)
    disk_x = r.randint(53, 88)
    disk_y = horizon - r.randint(34, 56)
    if chosen["time"] == "night":
        disk_y -= 13
    radius = r.randint(18, 24) if chosen["time"] != "night" else r.randint(13, 17)
    # The waterline anchors each keel. Farther boats are smaller.
    boats = []
    rig = stream(seed, "hulls")
    for i, u in enumerate(
        {0: [], 1: [r.randint(54, 92)], 2: [58, 105], 3: [38, 82, 111]}[chosen["boats"]]
    ):
        y = horizon + [r.randint(46, 57), r.randint(21, 29), r.randint(8, 16)][i]
        # Each boat has its own physical size in addition to perspective.
        mast = (
            y - horizon + rig.randint(5, 12)
            if i == 0
            else (y - horizon) * rig.uniform(0.69, 0.86)
        )
        boats.append([x(u), y, round(mast / 51, 2)])
    bird_x = x(114)
    if chosen.get("gulls_side"):
        bird_x = 64 if chosen["gulls_side"] == "left" else 192
    return {
        "prompt": prompt,
        "seed": seed,
        "explicit": facts,
        "unparsed": unparsed,
        "defaults": {k: v for k, v in defaults.items() if k not in facts},
        "resolved": chosen,
        "rules": {
            "landmark": "Stand on the raised shore. A lighthouse includes a keeper’s house.",
            "boats": "Anchor the hulls on open water opposite the headland. More distant boats appear smaller.",
            "lighting": "Place the disk over the open water and center its reflection below it.",
            "style": "Use a paper border, distant islands, clouds and foreground plants. Set any title in uppercase.",
        },
        "geometry": {
            "horizon": horizon,
            "shore_tip": x(head),
            "landmark_base": [x(land_x), foot],
            "landmark_scale": scale,
            "light_disk": [x(disk_x), disk_y, radius],
            "boats": boats,
            "flock": [bird_x, r.randint(67, 83)],
        },
    }
