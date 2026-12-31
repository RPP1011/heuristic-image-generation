"""Verify raw Soft-TIFA output coverage and reproduce both upstream averages."""

import json
import math
from pathlib import Path

from scipy.stats import gmean

from benchmarks.geneval2.prepare import ROOT, get_data


def audit(rows, scores):
    if len(scores) != len(rows) or not rows:
        raise ValueError("Incomplete prompt coverage")
    for i, (r, s) in enumerate(zip(rows, scores, strict=True)):
        if len(s) != len(r["vqa_list"]) or not s:
            raise ValueError(f"Wrong question count for prompt {i}")
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v < 0
            for v in s
        ):
            raise ValueError(f"Bad answer value for prompt {i}")
    return {
        "prompts": len(rows),
        "questions": sum(map(len, scores)),
        "values_over_one": sum(x > 1 for s in scores for x in s),
        "soft_tifa_am": 100 * sum(sum(s) / len(s) for s in scores) / len(rows),
        "soft_tifa_gm": 100 * sum(gmean(s) for s in scores) / len(rows),
    }


if __name__ == "__main__":
    rows = get_data()
    paths = json.loads((ROOT / "image_paths.json").read_text())
    if set(paths) != {r["prompt"] for r in rows} or not all(
        Path(x).exists() for x in paths.values()
    ):
        raise ValueError("Incomplete image mapping")
    print(
        json.dumps(
            audit(rows, json.loads((ROOT / "scores.json").read_text())), indent=2
        )
    )
