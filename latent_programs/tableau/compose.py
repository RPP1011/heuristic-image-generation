"""Compile explicit noun phrases and relations to one variable-length editable program."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from affinity.generate import subject
from backdrops.generate import backdrop
from claims import generate as previous
from contours.generate import draw
from discovery.geometry import decode, scene
from layout.place import axis_sign, strength
from pigments.data import WORDS as COLORS
from pigments.generate import apply, swatches
from recurrence.generate import vocab as load_vocabulary

SIZE = {"small": 0.65, "medium": 1.0, "large": 1.46}
RELATION = re.compile(r"\b(?:to the )?(left|right)(?: of)?\b|\b(above|below)\b")


@dataclass(frozen=True)
class Entity:
    noun: str
    color: str | None = None
    size: str | None = None


def parse(prompt, known):
    text = " ".join(prompt.lower().split()).rstrip(".")
    if not text or not re.fullmatch("[a-z. ]+", text):
        raise ValueError("Use one sentence per relation, separated by periods.")
    entities = []
    relations = []

    def mention(phrase):
        tokens = phrase.split()
        if tokens and tokens[-1] == "is":
            tokens.pop()
        article = tokens.pop(0) if tokens and tokens[0] in {"a", "an", "the"} else None
        if not tokens or tokens[-1] not in known:
            raise ValueError(f"Unknown subject in {phrase.strip()!r}.")
        word = tokens.pop()
        color = size = None
        for part in tokens:
            part = "grey" if part == "gray" else part
            if part in SIZE and not size:
                size = part
            elif part in COLORS and not color:
                color = part
            else:
                raise ValueError(f"Unsupported or repeated modifier {part!r}.")
        if article == "the":
            ids = [
                i
                for i, v in enumerate(entities)
                if v.noun == word
                and (not color or v.color == color)
                and (not size or v.size == size)
            ]
            if len(ids) != 1:
                raise ValueError(
                    f"Reference {phrase.strip()!r} needs exactly one earlier match."
                )
            return ids[0]
        if color and swatches()[word][color]["rgb"] is None:
            raise ValueError(f"No independent color estimate for {color} on {word}.")
        entities.append(Entity(word, color, size))
        return len(entities) - 1

    for sentence in text.split("."):
        spans = list(RELATION.finditer(sentence))
        if not spans and not entities:
            mention(sentence)
            continue
        if len(spans) != 1:
            raise ValueError("Use one relation per sentence.")
        m = spans[0]
        a = mention(sentence[: m.start()])
        b = mention(sentence[m.end() :])
        if a == b:
            raise ValueError("A subject cannot be placed relative to itself.")
        relations.append((a, m[1] or m[2], b))
    reached = {0}
    for _ in entities:
        for a, _, b in relations:
            if a in reached or b in reached:
                reached.update((a, b))
    if len(reached) != len(entities):
        raise ValueError(
            "Connect subjects across sentences with a definite reference such as 'the boat'."
        )
    return entities, relations


def offsets(group):
    centers = np.array([(p["x"], p["y"]) for p in group["parts"] if p["opacity"] >= 16])
    angle = np.deg2rad(group["angle"])
    c, s = np.cos(angle), np.sin(angle)
    points = centers @ np.array([[c, s], [-s, c]])
    border = 2 * (abs(c) + abs(s))
    return np.stack([points.min(0) - border, points.max(0) + border])


def paths(n, edges, box):
    # Difference constraints on the centers, one directed acyclic graph per axis.
    pos = np.zeros((n, 2))
    for _ in range(n):
        old = pos.copy()
        for a, b, k in edges:
            pos[b, k] = max(pos[b, k], pos[a, k] + box[a, k] + box[b, k] + 0.095)
        if np.array_equal(old, pos):
            break
    else:
        raise ValueError("The spatial relations contain a contradiction.")
    return pos


def solve(extents, relations):
    edges = []
    for i, r, j in relations:
        k, sign = axis_sign(r)
        edges.append((i, j, k) if sign < 0 else (j, i, k))
    box = extents / 2
    n = len(box)
    # Every added edge resolves at least one previously unconstrained collision.
    for _ in range(n * n + 1):
        pos = paths(n, edges, box)
        eq = np.abs(pos[:, None] - pos[None]) < box[:, None] + box[None] + 0.01
        pairs = np.argwhere(np.triu(eq.all(-1), 1))
        if not len(pairs):
            return pos
        a, b = pairs[0]
        candidates = []
        for k in (0, 1):
            for i, j in [(a, b), (b, a)]:
                try:
                    new = paths(n, [*edges, (i, j, k)], box)
                except ValueError:
                    continue
                span = (new + box).max(0) - (new - box).min(0)
                candidates.append((max(span) + 0.18 * min(span), int(i), int(j), k))
        if not candidates:
            raise ValueError("Could not separate the requested subjects.")
        edges.append(min(candidates)[1:])
    raise ValueError("Unresolved overlap.")


def place(groups, entities, relations):
    bounds = np.stack([offsets(g) for g in groups])
    side = np.ptp(bounds, axis=1)
    sizes = np.array(
        [
            SIZE[e.size]
            if e.size
            else np.clip(2 ** (0.22 * strength(e.noun)), 0.84, 1.16)
            for e in entities
        ]
    )
    if len(sizes) == 1:
        sizes *= 0.66
    scales = sizes / side.max(1)
    spans = side * scales[:, None]
    pos = solve(spans, relations)
    lo, hi = (pos - spans / 2).min(0), (pos + spans / 2).max(0)
    zoom = min(204.0, 230.0 / (hi - lo).max())
    locations = 128 + (pos - (hi + lo) / 2) * zoom
    for g, p, span, v in zip(groups, locations, bounds, scales, strict=True):
        percent = round(zoom * v * 100)
        if percent < 15 or percent > 2048:
            raise ValueError("This arrangement exceeds the renderer's scale range.")
        x, y = np.rint(p - span.mean(0) * percent / 100).astype(int)
        g.update(x=int(x), y=int(y), width=percent, height=percent)


def compile_scene(prompt, seed=23, *, model=previous, lessons=True):
    vocab = load_vocabulary(model.ROOT, lessons)
    names, edges = parse(prompt, vocab)
    rng = np.random.default_rng(seed)
    exposure = rng.uniform(0.95, 1.06)
    tint = rng.normal(0, 0.43, 3)
    groups = []
    contexts = []
    identities = []
    for i, e in enumerate(names):
        modes = vocab[e.noun]
        occurrence = sum(other.noun == e.noun for other in names[:i])
        k, local = draw(e.noun, seed, occurrence, modes)
        g, _, context = subject(modes[k], local, bool(edges), exposure, tint)
        groups.append(g)
        contexts.append(context)
        identities.append(
            {**vars(e), "pose": k, "occurrence": occurrence, "group": i + 1}
        )
    place(groups, names, edges)
    setting = backdrop(contexts, exposure, tint, seed, draw=False)
    z = scene([setting, *groups], 256)
    apply(z, [(v.noun, v.color) for v in names])
    return z, {
        "entities": identities,
        "relations": [[a + 1, r, b + 1] for a, r, b in edges],
    }


def plan(prompt, seed=23, **kwargs):
    return compile_scene(prompt, seed, **kwargs)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=Path("drawing"))
    args = parser.parse_args()
    try:
        z, bindings = compile_scene(args.prompt, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, d in (("state", z), ("bindings", bindings)):
        (args.out / (name + ".json")).write_text(
            json.dumps(d, separators=(",", ":")) + "\n"
        )
    Image.fromarray(decode(z)).save(args.out / "image.png")


if __name__ == "__main__":
    main()
