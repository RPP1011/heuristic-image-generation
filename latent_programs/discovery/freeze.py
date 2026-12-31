"""Define a fixed challenge before scoring images, clips or judgments."""

import hashlib
import json
from itertools import combinations

import numpy as np

from .corpus import CACHE, OUT, split

ALIASES = {
    "airplane": ["plane", "aeroplane", "aircraft", "jet"],
    "backpack": ["rucksack", "knapsack"],
    "bicycle": ["bike", "cycle"],
    "boat": ["ship", "sailboat"],
    "broccoli": ["brocolli"],
    "car": ["automobile"],
    "cat": ["kitten", "kitty"],
    "couch": ["sofa"],
    "cow": ["bull", "cattle", "calf"],
    "cup": ["mug"],
    "dog": ["puppy", "hound"],
    "frisbee": ["flying disc"],
    "handbag": ["purse"],
    "keyboard": ["computer keyboard"],
    "laptop": ["laptop computer", "notebook computer"],
    "microwave": ["microwave oven"],
    "motorcycle": ["motorbike"],
    "mouse": ["computer mouse"],
    "person": [
        "human",
        "man",
        "woman",
        "boy",
        "girl",
        "people",
        "child",
        "adult",
        "men",
        "women",
        "children",
    ],
    "refrigerator": ["fridge"],
    "remote": ["remote control"],
    "sheep": ["lamb"],
    "skis": ["ski"],
    "snowboard": ["snow board"],
    "surfboard": ["surf board"],
    "tie": ["necktie", "neck tie"],
    "truck": ["lorry"],
    "tv": ["television", "tv set"],
    "phone": ["cell phone", "mobile phone", "telephone", "smartphone"],
    "racket": ["racquet", "tennis racket", "tennis racquet"],
    "shoe": ["sneaker"],
    "lamp": ["light fixture"],
    "tree": ["palm tree"],
    "helmet": ["crash helmet"],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    from pathlib import Path

    from motion.source import get

    train, lessons, support = split()
    words = json.loads(Path("run/assemblies/prompts.json").read_text())["words"]
    rng = np.random.default_rng(734721)
    pairs = [(a, b) for a, b in combinations(words, 2) if not support[a] & support[b]]
    rng.shuffle(pairs)
    usage = dict.fromkeys(words, 0)
    suite = []
    for i in range(100):
        # Balance exposure across nouns only. No image features or scores.
        a, b = min(pairs, key=lambda ab: sum((usage[w] + 1) ** 2 for w in ab))
        pairs.remove((a, b))
        if rng.integers(2):
            a, b = b, a
        usage[a] += 1
        usage[b] += 1
        for relation in ["above", "below"] if i % 2 else ["left of", "right of"]:
            suite.append([a, relation, b, 601 + i])
    frozen = {
        "words": words,
        "lessons": lessons,
        "aliases": ALIASES,
        "seeds": [1049, 2671, 3943, 5821],
        "pairs": suite,
        "train": sorted(train),
        "speech_sha": digest(CACHE / "speech.json"),
        "external_ids_sha": digest(OUT / "open-ids.txt"),
        "movi": {str(i): get("test", i) for i in [34, 35, 36, 37]},
        "coco": digest(Path("cache/knowledge/coco39.npz")),
    }
    print("noun counts", min(usage.values()), max(usage.values()))
    (OUT / "challenge.json").write_text(json.dumps(frozen, indent=1) + "\n")


if __name__ == "__main__":
    freeze()
