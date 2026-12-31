"""Offline term inspector. SQLite is only needed for pointing back to source evidence."""

import argparse
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from .model import Knowledge
from .observations import DB, FIELDS, ROOT
from .render import Program, generate, intervene, replay, single_term
from .study import OUT


def examples(word, field, prediction, db):
    index = list(FIELDS).index(field)
    groups = {}
    for (raw,) in db.execute(
        "SELECT data FROM event WHERE word=? AND fold IN ('fit','revision') ORDER BY rowid",
        (word,),
    ):
        e = json.loads(raw)
        value = e["values"][index]
        if value < 0:
            continue
        key = "agrees" if value == prediction else "disagrees"
        if key not in groups:
            groups[key] = {
                "source": e["source"],
                "record": e["record"],
                "observed": value,
            }
        if len(groups) == 2:
            break
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word", nargs="?", type=single_term)
    parser.add_argument(
        "--prior", type=single_term, help="preceding term for prediction only"
    )
    parser.add_argument("--field", choices=list(FIELDS), default="place")
    parser.add_argument("--instead", type=single_term)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=ROOT / "example")
    parser.add_argument(
        "--replay", type=Path, help="replay a written program without the learner"
    )
    parser.add_argument("--memory", type=Path, default=OUT / "memory.npz")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.replay:
        written = Program(**json.loads(a.replay.read_text()))
    else:
        if not a.word:
            parser.error("supply a single word or --replay")
        if a.seed < 0:
            parser.error("seed must be nonnegative")
        word = a.word
        model = Knowledge.load(a.memory)
        info = model.explain(a.field, word, a.prior or "")
        top = max(
            range(len(info["distribution"])), key=info["distribution"].__getitem__
        )
        if DB.exists():
            with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as db:
                info["word_evidence"] = examples(word, a.field, top, db)
        (a.out / "prediction.json").write_text(json.dumps(info, indent=2) + "\n")
        print(
            word,
            a.field,
            "unknown" if info["unknown"] else "observed",
            "top bin",
            top,
            "probability",
            round(info["distribution"][top], 4),
        )
        written = generate(model, word, a.seed)
        if a.instead:
            Image.fromarray(replay(written)[1]).save(a.out / "before.png")
            (a.out / "before.json").write_text(json.dumps(asdict(written)) + "\n")
            written = intervene(model, written, a.instead)
    (a.out / "program.json").write_text(json.dumps(asdict(written)) + "\n")
    Image.fromarray(replay(written)[1]).save(a.out / "after.png")
    print("recorded", a.out)


if __name__ == "__main__":
    main()
