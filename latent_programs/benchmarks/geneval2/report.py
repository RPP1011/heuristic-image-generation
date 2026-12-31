"""Report the official question lists without feeding labels back to generation."""

import argparse
import base64
import hashlib
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from statistics import mean

from PIL import Image
from scipy.stats import gmean

from benchmarks.geneval2.audit import audit
from benchmarks.geneval2.judge import LOG, SHA
from benchmarks.geneval2.prepare import ROOT, get_data


def records(scores):
    rows = get_data()
    if hashlib.sha256(LOG.read_bytes()).hexdigest() != SHA:
        raise ValueError("Program log mismatch")
    result = audit(rows, scores)
    data = []
    programs = map(json.loads, LOG.read_text().splitlines())
    for i, (r, s, p) in enumerate(zip(rows, scores, programs, strict=True)):
        if p["id"] != i or len(r["skills"]) != len(s):
            raise ValueError(i)
        data.append(
            {
                "id": i,
                "text": r["prompt"],
                "n": r["atom_count"],
                "program": p["program"],
                "sha": p["rgb_sha256"],
                "qa": [
                    [skill, q, a, v]
                    for skill, (q, a), v in zip(
                        r["skills"], r["vqa_list"], s, strict=True
                    )
                ],
                "am": 100 * mean(s),
                "gm": 100 * float(gmean(s)),
            }
        )
    return result, data


def breakdown(result, data):
    groups = defaultdict(list)
    skills = defaultdict(list)
    for r in data:
        groups[str(r["n"])].append(r)
        groups["rendered" if r["program"]["layers"] else "empty"].append(r)
        for k, _, _, score in r["qa"]:
            skills[k].append(score)

    def stats(items):
        return {
            "images": len(items),
            "empty": sum(not r["program"]["layers"] for r in items),
            "am": mean(r["am"] for r in items),
            "gm": mean(r["gm"] for r in items),
        }

    return {
        "overall": result,
        "groups": {name: stats(rows) for name, rows in groups.items()},
        "question_diagnostics": {
            name: {"count": len(v), "mean_x100": 100 * mean(v)}
            for name, v in skills.items()
        },
    }


def viewer(result, data):
    for r in data:
        dest = BytesIO()
        with Image.open(ROOT / "images" / f"{r['id']:04d}.png") as image:
            if hashlib.sha256(image.tobytes()).hexdigest() != r["sha"]:
                raise ValueError(r["id"])
            image.resize((396, 396)).save(dest, format="JPEG", quality=88)
        r["thumb"] = base64.b64encode(dest.getvalue()).decode()
    template = Path(__file__).with_name("review.html").read_text()
    payload = json.dumps(
        {"scores": result, "data": data}, separators=(",", ":")
    ).replace("</", "<\\/")
    (ROOT / "review.html").write_text(template.replace("__PAYLOAD__", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    result, data = records(json.loads((ROOT / "scores.json").read_text()))
    report = breakdown(result, data)
    print(json.dumps(report, indent=2))
    (ROOT / "breakdown.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.viewer:
        viewer(report, data)
