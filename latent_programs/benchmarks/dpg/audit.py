"""Independently check ELLA's per-question transcript and per-grid scores."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from benchmarks.dpg.prepare import ROOT, SIDE, inputs


def graph(rows, all_rows=False):
    # The pinned scorer skips *the first data row* even after consuming the header.
    questions = defaultdict(dict)
    for index, row in enumerate(rows):
        if index == 0 and not all_rows:
            continue
        item = row["item_id"]
        qid = int(row["proposition_id"])
        if qid in questions[item]:
            raise ValueError("Duplicate question ID")
        questions[item][qid] = (
            row["question_natural_language"],
            tuple(int(x) for x in row["dependency"].split(",") if int(x)),
        )
    return questions


def missing(questions):
    return {
        k
        for k, qs in questions.items()
        if any(p not in qs for _, deps in qs.values() for p in deps)
    }


def gated(questions, answers):
    # Match a single ordered update, including any forward dependencies.
    scores = {i: answers[i] == "yes" for i in questions}
    for i, (_, deps) in questions.items():
        if not all(scores[p] for p in deps):
            scores[i] = False
    return mean(scores.values())


def audit(questions, details, results, side=SIDE):
    boxes = [
        (x * side, y * side, (x + 1) * side, (y + 1) * side)
        for y in range(2)
        for x in range(2)
    ]
    bad = missing(questions)
    expected = {
        (key, str(box)): list(qs.items())
        for key, qs in questions.items()
        for box in boxes[: 1 if key in bad else 4]
    }
    answers = defaultdict(dict)
    for line in details:
        match = re.fullmatch(
            r"(.*?\.png), (\(\d+, \d+, \d+, \d+\)), (.*)", line.rstrip("\r\n")
        )
        if not match:
            raise ValueError("Malformed answer line")
        filename, box, text = match.groups()
        key = (Path(filename).stem, box)
        if key not in expected or len(answers[key]) >= len(expected[key]):
            raise ValueError(f"Unexpected answer: {key}")
        qid, (question, _) = expected[key][len(answers[key])]
        prefix = question + ", "
        if not text.startswith(prefix) or not text[len(prefix) :]:
            raise ValueError(f"Question order mismatch: {key}")
        answers[key][qid] = text[len(prefix) :]
    if any(len(answers[k]) != len(items) for k, items in expected.items()):
        raise ValueError("Incomplete answer coverage")
    reported = {}
    final = []
    for line in results:
        line = line.rstrip("\r\n")
        if line.startswith("DPG-Bench score: "):
            final.append(float(line.split(": ", 1)[1]))
        if ".png, " not in line:
            continue
        path, *values = line.rsplit(", ", 5)
        item = Path(path).stem
        if item in reported or item not in questions or item in bad:
            raise ValueError(f"Unexpected score: {item}")
        scores = [gated(questions[item], answers[item, str(box)]) for box in boxes]
        calculated = [*scores, mean(scores)]
        if len(values) != 5 or any(
            not math.isclose(float(v), c, abs_tol=1e-10)
            for v, c in zip(values, calculated, strict=True)
        ):
            raise ValueError(f"Incorrect score: {item}")
        reported[item] = calculated[-1]
    if set(reported) != set(questions) - bad or not reported:
        raise ValueError("Incomplete grid coverage")
    total = mean(reported.values()) * 100
    if len(final) != 1 or not math.isclose(total, final[0], abs_tol=1e-9):
        raise ValueError("Incorrect or absent overall score")
    return {
        "grids": len(questions),
        "scored": len(reported),
        "skipped_for_missing_parent": sorted(bad),
        "answers": sum(map(len, answers.values())),
        "score_on_scored_grids": total,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--all-rows",
        action="store_true",
        help="Only for a diagnostic run after removing the skip in upstream code.",
    )
    args = parser.parse_args()
    prompts = inputs()
    with (ROOT / "dpg_bench/dpg_bench.csv").open(newline="") as f:
        qs = graph(csv.DictReader(f), args.all_rows)
    if set(qs) != set(prompts):
        raise ValueError("Unexpected ID set")
    with (
        args.results.open() as summary,
        args.results.with_name(args.results.stem + "_detail.txt").open() as details,
    ):
        print(json.dumps(audit(qs, details, summary), indent=2))
