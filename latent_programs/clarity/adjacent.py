"""Post-study layout extension. Not used to generate any scored images."""

import json
from pathlib import Path

from clarity.framed import Framed
from regions.language import _mentions, _tokens, parse


def horizontal(text, classes):
    """Resolve one undirected adjacency in mention order, honoring explicit directions."""
    parsed = parse(text, classes)
    if parsed["relation"] or [obj["count"] for obj in parsed["objects"]] != [1, 1]:
        return None
    tokens = _tokens(text)
    first, second = list(_mentions(tokens, classes))
    middle = tokens[first[1] : second[0]]
    if any(t in middle for t in ("not", "never", "without", "or")):
        return None
    for phrase in [
        ("beside",),
        ("next", "to"),
        ("alongside",),
        ("side", "by", "side"),
        ("adjacent", "to"),
    ]:
        if any(middle[i : i + len(phrase)] == phrase for i in range(len(middle))):
            return " ".join(phrase)
    return None


class Adjacent(Framed):
    def compile(self, text, seed):
        p = super().compile(text, seed)
        phrase = horizontal(text, self.classes)
        if phrase:
            a, b = p["layers"]
            gap = 0.04
            distance = gap + (a["size"][0] + b["size"][0]) / 2
            a["center"] = [0.5 - distance / 2, 0.5]
            b["center"] = [0.5 + distance / 2, 0.5]
            p["adjacency"] = {"phrase": phrase, "gap": gap, "order": "mention"}
            p["version"] = "framed-adjacent-1"
        return p


def check():
    model = Adjacent()
    report = []
    for line in Path("run/clarity_fresh.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["variant"] != "framed":
            continue
        p = model.compile(r["text"], r["seed"])
        if r["group"] != "pair":
            assert p["layers"] == r["program"]["layers"]
            continue
        a, b = p["layers"]
        before, after = r["program"]["layers"]
        x, y = before["center"]
        u, v = after["center"]
        assert all(
            old[k] == new[k]
            for old, new in [(before, a), (after, b)]
            for k in old
            if k != "center"
        )
        assert a["center"][0] + a["size"][0] / 2 < b["center"][0] - b["size"][0] / 2
        assert a["center"][1] == b["center"][1]
        report.append(
            {
                "id": r["id"],
                "original_horizontal": abs(x - u) > abs(y - v),
                "revised_centers": [a["center"], b["center"]],
            }
        )
    assert len(report) == 80
    Path("run/clarity_adjacency.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    check()
