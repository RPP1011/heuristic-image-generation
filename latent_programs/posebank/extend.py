"""Exploratory deployment with only the original single-stroke records replaced."""

import json
import subprocess
from pathlib import Path

import numpy as np

from partfirst.checks import frame
from partfirst.plates import WORDS, render_sheet
from partfirst.score import classify, features, sketch

from .install import make_patch
from .novelty import evaluate, points
from .pack import BASE, CACHE, OUT, compile_bank


def load(path):
    return json.loads(path.read_bytes())


def replace():
    programs, motions = load(BASE), load(CACHE / "motions.json")
    split = load(CACHE / "split_programs.json")
    assert list(split) == [w for w in programs if len(programs[w]["parts"]) == 1]
    programs.update(split)
    motions.update(load(CACHE / "split_motions.json"))
    # Keep every curve ID, including IDs used by just a few subjects.
    prior = (OUT / "bank.bin").read_bytes()
    shapes = np.frombuffer(prior, dtype="i1", offset=6, count=14 * prior[4]).reshape(
        -1, 7, 2
    )
    bank, info = compile_bank(programs, motions, shared=shapes)
    assert prior[: 6 + shapes.nbytes] == bank[: 6 + shapes.nbytes]
    (CACHE / "extended.bin").write_bytes(bank)
    (OUT / "extended-storage.json").write_text(json.dumps(info, indent=1) + "\n")
    make_patch(bank)
    print({k: v for k, v in info.items() if k != "uses"})
    return list(split), motions


def main():
    names, motions = replace()
    subprocess.run(["node", "posebank/sections.mjs"], check=True)
    poses = load(CACHE / "sections.json")
    assert list(poses) == names
    images = np.fromfile(CACHE / "sections.gray", dtype="u1").reshape(-1, 128, 128)
    labels = [w + " / " + str(i) for w in names for i in range(5)]
    render_sheet(images, labels, 5).save(OUT / "sections.png")
    source = Path("cache/partfirst")
    train, test = load(source / "train.json"), load(source / "test.json")
    gallery = np.array([[features(frame(sketch(d))) for d in test[w]] for w in WORDS])
    scores = classify(
        np.array([features(frame(im)) for im in images]), gallery
    ).reshape(len(names), 5, -1)
    stats = {}
    for word, reader in zip(names, scores, strict=True):
        refs = [[np.array(x) + 1j * np.array(y) for x, y in d] for d in train[word]]
        rows, _ = evaluate(
            list(map(points, poses[word])), refs, motions[word]["observed"]
        )
        for row, s in zip(rows, reader, strict=True):
            row["prediction"] = WORDS[s.argmax()]
            row["hit"] = bool(row["prediction"] == word and (s == s.max()).sum() == 1)
            row["strict"] = row["hit"] and row["pass"] and row["observed_pass"] is True
        stats[word] = {"active": len(motions[word]["evidence"]), "scores": rows}
        print(
            word,
            len(motions[word]["evidence"]),
            [r["comparable"] for r in rows[:1]],
            sum(r["strict"] for r in rows),
            [r["prediction"] for r in rows],
        )
    (OUT / "sections.json").write_text(json.dumps(stats, indent=1) + "\n")


if __name__ == "__main__":
    main()
