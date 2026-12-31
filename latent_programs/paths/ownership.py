"""Join masks only to sealed sampling maps. Keep identical poses paired."""

import json
from collections import defaultdict

import numpy as np
import orjson

from consensus.data import ROOT as OLD
from consensus.fusion import Q
from discovery.hidden import interval
from distinctive.attribution import report, trace_ids
from knowledge.grounding import masks
from provenance.evaluate import votes
from provenance.trace import digest

from .data import CACHE, ROOT
from .render import NAMES
from .score import write


def evaluate(records, maps):
    answer = report(records, maps, methods=NAMES)
    base = json.loads((OLD / "base-sources.json").read_bytes())
    new = json.loads((ROOT / "base-sources.json").read_bytes())
    lesson = json.loads((ROOT / "lessons-sources.json").read_bytes())
    for phase, meta in (("base", new), ("lessons", lesson)):
        previous = (
            base
            if phase == "base"
            else json.loads((OLD / "lessons-sources.json").read_bytes())
        )
        counts = np.zeros(3, int)
        for w, rows in meta.items():
            for t, b in zip(rows, previous[w], strict=True):
                for key in ("mirror", "sources"):
                    assert [b[key][i] for i in t["order"]] == t[key]
                counts[t["order"][0]] += 1
        answer[phase + "_reference"] = counts.tolist()
    choice = []
    for w, items in records.items():
        pairs = []
        for a, b, t in zip(items["previous"], items["paths"], new[w], strict=True):

            def read(row):
                return [row["values"][4], row["values"][8], row["values"][9]]

            pairs.append([*read(a), *read(b), int(t["order"][0] != 0)])
        choice.append(np.mean(pairs, 0))
    x = np.stack(choice)
    answer["reference"] = {
        "fields": ["first", "weighted", "rival"],
        "changed": interval(x[:, 6]),
        "gain": interval(x[:, 3:6] - x[:, :3]),
    }
    return answer


def run():
    maps = orjson.loads((ROOT / "maps.json").read_bytes())
    old = orjson.loads((OLD / "evaluation.json").read_bytes())
    labels = defaultdict(dict)
    for uid, w, m in masks(trace_ids(maps)):
        labels[str(uid)][w] = m
    rows = {}
    for w, original in old.items():
        prior = original["isolated"]
        data = rows[w] = {"previous": prior, "local": prior, "paths": []}
        for t in maps[w]["paths"]:
            with np.load(CACHE / "maps" / t["file"]) as f:
                sites, coeff = f["sites"], f["coeff"]
            assert digest(sites, coeff) == t["hash"] and digest(coeff) == t["bands"]
            assert (
                (coeff.sum(1) == Q).all()
                and coeff.min() > 0
                and coeff.max() <= 0.65 * Q
            )
            values = [
                votes(w, t["source_ids"], sites, v / Q, labels).tolist() for v in coeff
            ]
            data["paths"].append(
                {
                    "values": values[0],
                    "bands": [v[8:12] for v in values],
                    "poses": 1,
                    "singles": t["singles"],
                    "pairs": t["pairs"],
                }
            )
    (ROOT / "evaluation.json").write_bytes(orjson.dumps(rows) + b"\n")
    answer = evaluate(rows, maps)
    write("attribution", answer)
    print(answer["base_reference"], answer["lessons_reference"], answer["reference"])
    for k in ("previous", "paths", "paths-previous"):
        print(k, np.array(answer["poses"][k]["means"])[[4, 8, 9, 15, 16]].round(5))
        print(np.array(answer["detail"][k]["means"])[1, :, 0].round(5))


if __name__ == "__main__":
    run()
