"""Exploratory reevaluation only for trees that changed after one extra observation."""

import json
from pathlib import Path

from .evaluate import aggregate, evaluate
from .fit import HELD
from .probe import select


def run():
    original = json.loads(Path("run/tree_results.json").read_text())
    rows = []
    for row in original["robots"]:
        if row["name"] not in HELD:
            continue
        model, trace = select(row["name"])
        if trace["initial"] != trace["selected"]:
            revised = evaluate(row["name"], model)
            revised["methods"] = {
                **row["methods"],
                "initial": row["methods"]["tree"],
                **revised["methods"],
            }
            row = revised
        else:
            row["methods"]["initial"] = row["methods"]["tree"]
        row["probe"] = trace
        rows.append(row)
    scores = aggregate(rows, baselines=("initial", "add", "size"))
    out = {
        "held": scores,
        "robots": [{k: v for k, v in row.items() if k != "detail"} for row in rows],
    }
    Path("run/tree_recheck.json").write_text(json.dumps(out, indent=2) + "\n")
    print(scores["means"]["tree"])


if __name__ == "__main__":
    run()
