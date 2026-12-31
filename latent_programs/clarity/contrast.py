"""Audit follow-up interventions and record changed scenes."""

import json
from pathlib import Path

from clarity.analyze import compare, load
from clarity.controls import modify
from clarity.draw import ROOT
from clarity.readout import score


def main():
    groups = load()
    draws = json.loads((ROOT / "controls.json").read_text())
    scores = json.loads((ROOT / "controlled.json").read_text())
    output = []
    for row, verdict in zip(draws, scores, strict=True):
        assert score(row, verdict["detections"]) == verdict
        pair = groups[row["id"]]
        kind = row["variant"]
        assert kind not in pair
        assert modify(pair["original"]["program"], kind) == row["program"]
        pair[kind] = {**row, **verdict}
        output.append(pair[kind])
    assert len(output) == 320
    summary = {}
    for name in ["smaller", "half", "natural", "shaded"]:
        subset = [pair for pair in groups.values() if name in pair]
        assert len(subset) == 80
        summary[name] = compare(subset, "original", name)
    print(json.dumps(summary, indent=1))
    Path("run/clarity_controls.json").write_text(json.dumps(summary, indent=2) + "\n")
    Path("run/clarity_controls.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in output)
    )


def confirmation():
    draws = json.loads((ROOT / "confirm.json").read_text())
    scores = json.loads((ROOT / "confirmed.json").read_text())
    groups = {}
    output = []
    for row, verdict in zip(draws, scores, strict=True):
        assert score(row, verdict["detections"]) == verdict
        idx = row["id"]
        g = groups.setdefault(idx, {})
        assert row["variant"] not in g
        g[row["variant"]] = {**row, **verdict}
        output.append(g[row["variant"]])
    assert sorted(groups) == list(range(240)) and len(output) == 480
    for pair in groups.values():
        a, b = pair["baseline"], pair["framed"]
        assert (a["text"], a["seed"]) == (b["text"], b["seed"])
        for old, new in zip(
            a["program"]["layers"], b["program"]["layers"], strict=True
        ):
            assert all(
                old[k] == new[k]
                for k in ["annotation", "center", "color", "flip", "label"]
            )
            assert max(new["size"]) <= 0.450001
    summary = {"overall": compare(list(groups.values()), "baseline", "framed")}
    for name in ("single", "pair", "tinted"):
        subset = [pair for pair in groups.values() if pair["baseline"]["group"] == name]
        assert len(subset) == 80
        summary[name] = compare(subset, "baseline", "framed")
    Path("run/clarity_fresh.json").write_text(json.dumps(summary, indent=2) + "\n")
    Path("run/clarity_fresh.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in output)
    )


if __name__ == "__main__":
    main()
    confirmation()
