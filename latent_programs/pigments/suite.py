"""Frozen attribute interventions, in challenge order."""

import json

from discovery.review import SET, tasks

from .data import ROOT, WORDS


def trials():
    original = {(tuple(terms), s): k for k, (_, terms, s) in tasks().items()}
    out = {}

    def append(i, terms, s):
        for j in (0, 1):
            a, b = (
                WORDS[(i + 5 * j) % len(WORDS)],
                WORDS[(i + 5 * (1 - j)) % len(WORDS)],
            )
            prompt = f"{a} {terms[0]}"
            if len(terms) > 1:
                prompt += f" {terms[1]} {b} {terms[2]}"
            out[f"c{len(out):03d}"] = [prompt, s, original[tuple(terms), s]]

    for i, w in enumerate(SET["words"] + list(SET["lessons"])):
        append(i, [w], SET["seeds"][0])
    order = {}
    for a, r, b, s in SET["pairs"]:
        append(order.setdefault(s, len(order)), [a, r, b], s)
    assert len(out) == 560 and len(order) == 100
    return out


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "suite.json").write_text(json.dumps(trials(), indent=1) + "\n")
