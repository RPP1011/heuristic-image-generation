"""Parse one source-color-qualified recoloring command, without image access."""

import re

from regions.palette import PALETTE

_SOURCES = {"red", "orange", "yellow", "green", "blue", "pink", "purple"}
_VERB = r"(?:please )?(?:turn|make|paint|recolou?r|change(?: the colou?r of)?) (?:the |an? )?"
_COMMANDS = (
    # "Turn the red bus blue" or "Change the color of the red bus to blue".
    re.compile(
        _VERB + r"(?P<source>[a-z]+) (?P<noun>[a-z ]+?)(?: to)? (?P<target>[a-z]+)[.!]?"
    ),
    # "Recolor the bus from red to blue".
    re.compile(
        _VERB + r"(?P<noun>[a-z ]+) from (?P<source>[a-z]+) to (?P<target>[a-z]+)[.!]?"
    ),
)


def parse(text, classes):
    """Return source, canonical noun and target, or None for unsupported edits.

    Match the entire command so that qualifiers, negation or extra objects
    cannot silently disappear. The caller supplies canonical category names.
    """
    if not isinstance(text, str):
        return None
    command = " ".join(text.lower().split())
    for pattern in _COMMANDS:
        match = pattern.fullmatch(command)
        if not match:
            continue
        source, noun, target = match.group("source", "noun", "target")
        if source not in _SOURCES or target not in PALETTE or source == target:
            continue
        labels = {name for name in classes if name.lower() == noun}
        if len(labels) == 1:
            return {"source": source, "noun": labels.pop(), "target": target}
    return None
