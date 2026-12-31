"""Use quantized geometric rules as editable edges between foreground layers."""

from copy import deepcopy

import numpy as np

from clarity.adjacent import Adjacent
from relations.layout import solve
from relations.phrases import Reader
from relations.rules import Rules


def connection(edge, layers, rules):
    i, j = edge["i"], edge["j"]
    a, b = layers[i]["label"], layers[j]["label"]
    pred = rules.predict(a, b, edge["bridge"])
    dx, dy, logratio = pred["mean"]
    # Left/right is arbitrary in the fitted templates. Use reading order
    # unless an explicit directional constraint overrides it in the solver.
    return {**edge, **pred, "weight": 1.0, "vector": [-dx, dy, logratio]}


def reflow(p):
    q = deepcopy(p)
    q.pop("contact", None)
    q.pop("draw_order", None)
    base = [
        {**current, "center": original["center"], "size": original["size"]}
        for original, current in zip(q["base"], q["layers"], strict=True)
    ]
    q["layers"] = solve(base, q["edges"])
    return q


def change(p, index, *, vector=None, hard=None):
    """Change one directed edge. Omitting the direction clears its constraint."""
    q = deepcopy(p)
    edge = q["edges"][index]
    edge["hard"] = hard
    if vector is not None:
        v = np.asarray(vector, float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError("expected three finite coordinates")
        edge["vector"] = v.tolist()
    edge["override"] = True
    return reflow(q)


class RelationModel(Adjacent):
    def __init__(self):
        super().__init__()
        self.reader = Reader(self.classes)
        self.rules = Rules()

    def render(self, program):
        if "draw_order" in program:
            layers = program["layers"]
            order = program["draw_order"]
            if sorted(order) != list(range(len(layers))):
                raise ValueError("expected one draw index per layer")
            program = {**program, "layers": [layers[i] for i in order]}
        return super().render(program)

    def compile(self, text, seed=0):
        p = super().compile(text, seed)
        labels, links = self.reader.read(text)
        layers = p["layers"]
        p["version"] = "relations-1"
        p["edges"] = []
        p["base"] = deepcopy(layers)
        if labels != [layer["label"] for layer in layers]:
            p["fallback"] = "mention and layer counts differ"
            return p
        for link in links:
            if link["bridge"] or link["hard"]:
                p["edges"].append(connection(link, layers, self.rules))
        return reflow(p)
