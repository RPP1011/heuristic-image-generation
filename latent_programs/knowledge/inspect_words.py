"""Build a self-contained view of the frozen pilot without photos or transcripts."""

import json
from pathlib import Path

import numpy as np

from .fetch import ROOT
from .model import Knowledge, query
from .observations import reserved
from .study import OUT


def build():
    model = Knowledge.load(OUT / "memory.npz")
    grounding = json.loads((OUT / "grounding.json").read_text())
    swaps = json.loads((OUT / "interventions.json").read_text())
    cases = {r["word"]: r for r in swaps["cases"]}
    names = list(cases)
    examples = [query(w) for w in names]
    positions = model.batch("place", examples)
    colors = model.batch("color", examples)
    support = model.tables["place"][0].lookup(model.inputs(examples)[0]).sum(1)
    records = {}
    for i, w in enumerate(names):
        scores = colors[i]
        best = np.argsort(-scores, kind="stable")[:5]
        records[w] = {
            "n": int(support[i]),
            "reserved": reserved(w),
            "location": positions[i].round(6).tolist(),
            "colors": [[int(k), round(float(scores[k]), 6)] for k in best],
            "scores": {},
            "substitute": cases[w]["substitute"],
            "pixels": cases[w]["swap"],
        }
    with (OUT / "terms.jsonl").open() as lines:
        for line in lines:
            data = json.loads(line)
            if data["word"] in records:
                bits = data["bits"]
                records[data["word"]]["scores"].setdefault(data["corpus"], {})[
                    data["field"]
                ] = [data["events"], bits["before"], bits["program"], bits["history"]]
    payload = json.dumps(
        {
            "terms": records,
            "overall": grounding["auc"],
            "categories": grounding["by_name"],
        },
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    html = (
        Path(__file__)
        .with_name("inspector.html")
        .read_text()
        .replace("/*DATA*/", payload)
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = ROOT / "knowledge.html"
    dest.write_text(html)
    print(dest, len(records))


if __name__ == "__main__":
    build()
