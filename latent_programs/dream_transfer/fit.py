"""Fit a portable planner using the six existing prompt, plan, scene triples."""

import argparse
import json
import re
import subprocess
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from dream_sample.generate import draw_scene, plan
from promptcraft.fit import CONCRETE, NOUNS, PARENTS, WN

HERE = Path(__file__).resolve().parent
WORDS = re.compile("[a-z]+", re.IGNORECASE)


def compact(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def old(text):
    try:
        return plan(text)
    except ValueError:
        return {}


def annotate(prompt, attrs, scene):
    # Observe what selects a program and what changes an individual slot.
    # Only perform interventions on the training caption's own words.
    anchors, edits = [], {}
    for word in dict.fromkeys(WORDS.findall(prompt.lower())):
        if old(word).get("family") == attrs["family"]:
            anchors.append(word)
        masked = old(re.sub(rf"\b{word}\b", "", prompt, flags=re.IGNORECASE))
        if masked.get("family") != attrs["family"]:
            continue
        for key, value in attrs.items():
            if value != masked[key]:
                changes = edits.setdefault(key, {"absent": masked[key], "cues": []})
                changes["cues"].append(word)
    literal = {s["text"]["value"] for s in scene["surfaces"].values() if "text" in s}
    for key, feature in edits.items():
        if attrs[key] in literal:
            feature["quoted"] = True
    return anchors, edits


@lru_cache(None)
def ancestors(sense):
    distances = {sense: 0}
    frontier = {sense}
    for step in (1, 2):
        frontier = {
            p
            for s in frontier
            for p in PARENTS.get(s, [])
            if p in CONCRETE and p not in distances
        }
        distances.update(dict.fromkeys(frontier, step))
    return distances


def vocabulary(roles, heads):
    # First sense only. Keep synonyms and short paths to known part names.
    # Restrict family selection to synonyms, never siblings.
    index = defaultdict(list)
    for word in sorted(roles | heads):
        if word in NOUNS:
            for s, d in ancestors(NOUNS[word]).items():
                index[s].append((word, d))
    aliases = {}
    for word, sense in NOUNS.items():
        if not word.isalpha() or sense not in CONCRETE:
            continue
        found = {}
        for s, d in ancestors(sense).items():
            for target, offset in index.get(s, []):
                distance = d + offset
                if target == word or (target not in roles and distance):
                    continue
                found[target] = min(distance, found.get(target, 99))
        if found:
            aliases[word] = found
    return aliases


def materials(words, seed):
    evidence = json.loads(
        subprocess.check_output(
            ["node", str(HERE / "probe.mjs")],
            input=compact({"words": sorted(words), "seed": seed}).encode(),
        )
    )
    # Fit a shared affine map from an observed base tone to each requested
    # color, using only matched surfaces that changed between native plans.
    if not evidence["probes"]:
        return {}, evidence
    pairs = np.array([v["values"] for v in evidence["probes"]], dtype=float)
    x = pairs.reshape(-1, 3)
    x = np.column_stack((x, np.ones(len(x))))
    maps = {}
    for j, color in enumerate(evidence["palette"]):
        y = np.repeat(pairs[:, j, :], pairs.shape[1], axis=0)
        maps[color] = np.linalg.lstsq(x, y, rcond=None)[0].round(7).tolist()
    return maps, evidence


class Bank:
    """Share unchanged surface records between ablations. Order carries depth."""

    def __init__(self):
        self.ids = {}
        self.parts = []
        self.programs = []

    def put(self, p):
        refs = {}
        for i, (name, surf) in enumerate(p["surfaces"].items(), 1):
            rec = surf.copy()
            assert rec.pop("depth") == i
            if "grain" in rec:
                # Store the seed separately so shifted depth doesn't duplicate a part.
                seed = rec["grain"][-1]
                rec["grain"] = rec["grain"][:-1]
            ident = compact(rec)
            if ident not in self.ids:
                self.ids[ident] = len(self.parts)
                self.parts.append(rec)
            k = self.ids[ident]
            refs[name] = [k, seed] if "grain" in rec else [k]
        self.programs.append({"units": p["units"], "groups": p["groups"], "refs": refs})
        return len(self.programs) - 1


def fit(src, out):
    out.mkdir(parents=True, exist_ok=True)
    training = json.loads((src / "selected.json").read_text())
    assert len({row["index"] for row in training}) == len(training) == 6
    bank = Bank()
    names, heads = set(), set()
    records = []
    seen = set()
    for row in training:
        folder = src / str(row["number"])
        data = json.loads((folder / "plan.json").read_text())
        scene = json.loads((folder / "scene.json").read_text())
        prompt, attrs, seed = data["prompt"], data["attributes"], data["seed"]
        assert row["prompt"] == prompt and seed == 2024
        assert attrs == plan(prompt) and scene == draw_scene(attrs, seed)
        anchors, edits = annotate(prompt, attrs, scene)
        assert anchors
        heads.update(anchors)
        record = {
            "number": row["number"],
            "anchors": anchors,
            "observed": attrs,
            "effects": edits,
            "variants": [],
        }
        # Only the observed value and the value obtained by deleting a cue
        # are available. Collapse variants with identical control settings.
        choices = {k: [v["absent"], attrs[k]] for k, v in edits.items()}
        for combination in product(*choices.values()):
            a = attrs | dict(zip(choices, combination))
            p = scene if a == attrs else draw_scene(a, seed)
            signature = sha256(compact(p).encode()).digest()
            if signature in seen:
                continue
            seen.add(signature)
            groups = sorted({s["parent"] for s in p["surfaces"].values()})
            names.update(w for g in groups for w in WORDS.findall(g))
            record["variants"].append(
                {"controls": a, "groups": groups, "program": bank.put(p)}
            )
        records.append(record)
    transforms, probes = materials(heads, seed)
    model = {
        "seed": seed,
        "records": records,
        "lexicon": vocabulary(names, heads),
        "maps": transforms,
        "wordnet": WN,
    }
    files = {
        "model.json": model,
        "bank.json": {"parts": bank.parts, "programs": bank.programs},
        "probes.json": probes,
        "training.json": training,
    }
    for filename, obj in files.items():
        data = compact(obj).encode()
        (out / filename).write_bytes(data)
        print(filename, len(data), sha256(data).hexdigest())
    for row in records:
        print(row["number"], row["anchors"], row["effects"], len(row["variants"]))
    print(
        len(bank.parts),
        "unique records",
        sum(len(p["refs"]) for p in bank.programs),
        "surface references",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    fit(args.src, args.out)
