"""Add a per-split maximal-coupling view to an existing inspection gallery."""

import json
from pathlib import Path

from planning.coupled import Pair
from planning.data import ROOT
from planning.model import Planner
from planning.report import build, png


def main():
    m = Planner()
    data = json.loads((ROOT / "rows.json").read_text())
    audit = json.loads(Path("run/plan_coupled.json").read_text())["draws"]
    for row, result in zip(data, audit, strict=True):
        text, seed = row["text"], row["seed"]
        g, p, r = m.generate(text, seed, inspect=True)
        assert png(m.decode(g)) == row["images"]["plan"]
        other, alt, _ = m.generate(text, seed, mute=("intent",), couple_to=Pair(p, r))
        row["images"]["paired"] = png(m.decode(other))
        changed = 0
        for k, values in row["splits"].items():
            for j, v in enumerate(values):
                y, x = divmod(j, int(k))
                v["paired"] = alt["splits"][k][y][x]
                changed += v["paired"] != v["id"]
        assert changed / 320 == result["rollout"]
    (ROOT / "rows.json").write_text(json.dumps(data, separators=(",", ":")))
    build()


if __name__ == "__main__":
    main()
