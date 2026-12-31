"""Blind naming and image evidence. Only this evaluator knows the answer key."""

import argparse
import base64
import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .corpus import CACHE, OUT
from .generate import plan
from .geometry import decode
from .hidden import interval

REVERSE = {
    "left of": "right of",
    "right of": "left of",
    "above": "below",
    "below": "above",
}
SET = json.loads((OUT / "challenge.json").read_text())


def tasks():
    jobs = []
    for kind, words in [("base", SET["words"]), ("novel", SET["lessons"])]:
        for w in words:
            for s in SET["seeds"]:
                jobs.append((kind, [w], s))
    jobs.extend(("pair", [a, r, b], s) for a, r, b, s in SET["pairs"])
    assert len(jobs) == 520
    order = np.random.default_rng(30929).permutation(len(jobs))
    return {f"p{i:03d}": jobs[j] for i, j in enumerate(order)}


def image_job(row):
    cv2.setNumThreads(1)
    kind, terms, seed = row
    prompt = " ".join(terms)
    z = plan(prompt, seed)
    if kind == "base":
        assert z == plan(prompt, seed, lessons=False)
    b = io.BytesIO()
    Image.fromarray(decode(z)).save(b, format="PNG")
    return b.getvalue()


def export():
    jobs = tasks()
    manifest = {}
    with (
        ProcessPoolExecutor(max_workers=3) as workers,
        zipfile.ZipFile(OUT / "images.zip", "w") as arc,
    ):
        for (key, row), png in zip(
            jobs.items(),
            workers.map(image_job, jobs.values(), chunksize=4),
            strict=True,
        ):
            manifest[key] = {
                "group": row[0],
                "terms": row[1],
                "seed": row[2],
                "sha256": hashlib.sha256(png).hexdigest(),
            }
            arc.writestr(key + ".png", png)
    (OUT / "key.json").write_text(json.dumps(manifest, indent=1) + "\n")
    bundle()


def bundle():
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((OUT / "key.json").read_text())
    pics = []
    with zipfile.ZipFile(OUT / "images.zip") as arc:
        for key, row in manifest.items():
            b = arc.read(key + ".png")
            assert hashlib.sha256(b).hexdigest() == row["sha256"]
            pics.append([key, row["group"] == "pair", base64.b64encode(b).decode()])
    # The key stays out of the participant file. Order randomized per reviewer.
    deck = hashlib.sha256((OUT / "images.zip").read_bytes()).hexdigest()
    data = json.dumps({"deck": deck, "pics": pics}, separators=(",", ":"))
    page = Path("discovery/review.html").read_text().replace("__DATA__", data)
    (CACHE / "blind.html").write_text(page)


def clean(text):
    s = " ".join(re.findall("[a-z]+", text.lower()))
    return re.sub("^(?:a|an|the) ", "", s)


def accepts(target, guess):
    forms = {target, *SET["aliases"].get(target, [])}
    for name in tuple(forms):
        if name.endswith("s"):
            continue
        if name.endswith("y") and name[-2] not in "aeiou":
            forms.add(name[:-1] + "ies")
        else:
            forms.add(name + ("es" if name.endswith(("x", "sh", "ch", "z")) else "s"))
    return clean(guess) in forms


def correct(terms, row):
    if row is None:
        return False
    if not isinstance(row, list) or not all(isinstance(w, str) for w in row):
        raise ValueError("Invalid response")
    if len(row) != len(terms):
        raise ValueError("Expected a full response or an unclear answer")
    if len(terms) == 1:
        return accepts(terms[0], row[0])
    a, r, b = terms
    x, q, y = row
    if q == REVERSE[r]:
        x, y = y, x
    elif q != r:
        return False
    return accepts(a, x) and accepts(b, y)


def tally(ballots, deck):
    jobs = tasks()
    voters = set()
    if len(ballots) != 3:
        raise ValueError("Three independent completed ballots required")
    for ballot in ballots:
        who = ballot["participant"].strip().lower()
        if not who or who in voters:
            raise ValueError("Distinct reviewers required")
        voters.add(who)
        if ballot["deck"] != deck or set(ballot["answers"]) != set(jobs):
            raise ValueError("Incomplete or different test")
    counts = defaultdict(lambda: defaultdict(list))
    hits = {}
    for key, (kind, terms, seed) in jobs.items():
        votes = sum(correct(terms, b["answers"][key]) for b in ballots)
        hits[key] = votes
        unit = seed if kind == "pair" else terms[0]
        counts[kind][unit].append(votes >= 2)
    out = {"votes": hits}
    for kind, values in counts.items():
        per_unit = np.array([np.mean(v) for v in values.values()])
        out[kind] = {
            "correct": sum(sum(v) for v in values.values()),
            "average": interval(per_unit),
            "at_least_two": sum(sum(v) >= 2 for v in values.values()),
        }
    out["naming_thresholds"] = (
        out["base"]["correct"] >= 128
        and out["base"]["at_least_two"] >= 40
        and out["novel"]["correct"] >= 26
        and out["pair"]["correct"] >= 140
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draw", action="store_true")
    parser.add_argument("--bundle", action="store_true")
    parser.add_argument("--ballots", nargs=3, type=Path)
    args = parser.parse_args()
    if args.draw:
        export()
    elif args.bundle:
        bundle()
    elif args.ballots:
        deck = hashlib.sha256((OUT / "images.zip").read_bytes()).hexdigest()
        result = tally([json.loads(p.read_text()) for p in args.ballots], deck)
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()
