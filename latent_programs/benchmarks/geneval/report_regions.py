"""Post-hoc failure accounting. Never imported by the sampler."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def measure(folder):
    rows = [json.loads(x) for x in (folder / "programs.jsonl").read_text().splitlines()]
    keys = {(r["id"], r["sample"]): r for r in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate program")
    details = defaultdict(list)
    outcomes = defaultdict(list)
    for line in (folder / "results.jsonl").read_text().splitlines():
        verdict = json.loads(line)
        file = Path(verdict["filename"])
        i, k = int(file.parts[-3]), int(file.stem)
        entry = keys.pop((i, k))
        if entry["program"]["seed"] != 42 + k:
            raise ValueError("unexpected seed")
        outcomes[i].append(int(verdict["correct"]))
        need = json.loads(verdict["metadata"])["include"]
        found = json.loads(verdict["details"])
        # The judge already removed detections below its per-task threshold.
        complete = all(len(found.get(req["class"], [])) >= req["count"] for req in need)
        tag = verdict["tag"]
        reason = (
            "pass"
            if verdict["correct"]
            else "other_failure"
            if complete
            else "missing_detection"
        )
        details[tag].append((i, reason))
    if (
        keys
        or len(rows) != 2212
        or len(outcomes) != 553
        or any(len(v) != 4 for v in outcomes.values())
    ):
        raise ValueError("incomplete")
    return {
        "unique_rgb": len({r["rgb_sha256"] for r in rows}),
        "distinct_annotations": len(
            {l["annotation"] for r in rows for l in r["program"]["layers"]}
        ),
        "empty_programs": sum(not r["program"]["layers"] for r in rows),
        "prompts_by_passing_seed_count": dict(
            sorted(Counter(map(sum, outcomes.values())).items())
        ),
        "by_task": {
            tag: {
                "total": len(items),
                "prompt_count": len({i for i, _ in items}),
                "accuracy": mean(x == "pass" for _, x in items),
                **Counter(x for _, x in items),
            }
            for tag, items in sorted(details.items())
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(measure(parser.parse_args().folder), indent=2))
