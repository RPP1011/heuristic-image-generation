"""Compare both fits and preserve all results in the frozen order."""

import json

import cv2
import numpy as np

from discovery.hidden import interval
from seams import generate as previous
from seams.gallery import compare
from seams.report import report

from . import fixed, generate


def grouping():
    report = {}
    for phase, name in [("fit", "base"), ("lessons", "lessons")]:
        scores = json.loads((generate.ROOT / (phase + "-scores.json")).read_text())
        a, b = [
            json.loads((module.ROOT / (name + "-sources.json")).read_text())
            for module in [fixed, generate]
        ]
        rows = {}
        for word in a:

            def evidence(group, word=word, scores=scores):
                return np.mean([scores[word][k] for k in group], axis=0)

            x = np.stack(
                [
                    [
                        *evidence(i["sources"]),
                        *evidence(j["sources"]),
                        len(set(i["sources"]) & set(j["sources"])) / 3,
                        float(i["sources"][0] == j["sources"][0]),
                    ]
                    for i, j in zip(a[word], b[word], strict=True)
                ]
            )
            rows[word] = x.mean(0).tolist()
        t = np.array(list(rows.values()))
        report[phase] = {
            "columns": ["priority", "repeat", "contrast", "mismatch"],
            "fixed": interval(t[:, :4]),
            "regrouped": interval(t[:, 4:8]),
            "difference": interval(t[:, 4:8] - t[:, :4]),
            "shared_fraction": interval(t[:, 8]),
            "same_anchor": interval(t[:, 9]),
            "word_means": rows,
        }
    (generate.ROOT / "groups.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    grouping()
    compare(
        "Which object did the speaker mean?   /   First six prompts",
        [previous.ROOT, fixed.ROOT, generate.ROOT],
        ["Previous", "Change outlines", "Regroup observations"],
        generate.ROOT,
    )
    report(previous, fixed)
    report(fixed, generate)
