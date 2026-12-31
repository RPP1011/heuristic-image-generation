"""Build an offline solver and editor, or accept typed prompts on loopback."""

import json
from pathlib import Path

from assemblies.relations import dictionary as appearance
from backdrops.haar import weights as frequencies
from codec import GAIN
from confluence import field, studio
from confluence.code import book
from confluence.joint import vocabulary
from pigments.data import WORDS

from .choice import LAMBDA, TAIL, dictionary
from .generate import upgrade

HERE = Path(__file__).parent


def row(prompt, seed, mode):
    r = studio.row(prompt, seed, "light")
    basic = r["problem"]
    r["coarse"] = basic["ambient"]
    r["problem"] = {**upgrade(basic, r["meta"], seed), "method": "linked"}
    return r


def export(prompts=(), seed=1049):
    return page([row(p, seed, "light") for p in prompts or studio.EXAMPLES])


def page(rows):
    _, basis, atoms = field.tensors()
    patterns, edges = dictionary()
    weights = {
        "edge": field.EDGE,
        "tie": field.TIE,
        "obs": field.OBS,
        "env": field.ENV,
        "steps": field.STEPS,
        "basis": basis.ravel().tolist(),
        "atoms": atoms.ravel().tolist(),
        "gains": GAIN.tolist(),
        "book": book().ravel().tolist(),
        "slopeTable": {k: v["mean"].tolist() for k, v in frequencies().items()},
        "fullBasis": appearance().ravel().tolist(),
        "patterns": patterns.ravel().tolist(),
        "edges": edges.ravel().tolist(),
        "coupling": LAMBDA,
        "tail": TAIL,
    }
    payload = json.dumps(
        {
            "weights": weights,
            "rows": rows,
            "words": ", ".join(WORDS) + ".  " + ", ".join(sorted(vocabulary())) + ".",
        },
        separators=(",", ":"),
    )
    template = (studio.HERE / "editor.html").read_text()
    solver = (
        (studio.HERE / "solver.js")
        .read_text()
        .replace("function infer(problem)", "function inferPrior(problem)")
    )
    solver += "\n" + (HERE / "spatial.js").read_text()
    changes = [
        (
            "</style>",
            "#methods select{flex:1 0 210px} #methods small{margin:0} @media(max-width:580px){#methods small{flex-basis:100%}}</style>",
        ),
        ("Shape the scene", "Explore scene detail"),
        ("Editable experiment", "Spatial detail study"),
        ('<select id="policy"', '<select hidden id="policy"'),
        (
            '<div role="status"',
            """<div class="row" id="methods"><span class="label">Compare</span>
     <select id="method" aria-label="Inference method">
     <option value="prior">1 · Four averages</option>
     <option value="detail">2 · Signed contrasts</option>
     <option value="context">3 · Richer setting</option>
     <option value="linked" selected>4 · Coupled tokens</option>
     </select><small>Changing the method resets edits.</small></div>
     <div role="status" """,
        ),
        (
            "problem=clone(row.problem);",
            """problem=clone(row.problem);
     problem.method=$('method').value;
     if(['prior','detail'].includes(problem.method))problem.ambient=clone(row.coarse);""",
        ),
        (
            "(row.meta.mode==='light'?'Shared illumination':'Experimental pose coupling')",
            "$('method').selectedOptions[0].textContent",
        ),
        ("+' · '+r.meta.mode,i)", "+' · seed '+r.seed,i)"),
        (
            "$('reset').onclick=()=>load(index);",
            "$('reset').onclick=$('method').onchange=()=>load(index);",
        ),
        ("confluence.studio", "harmonics.studio"),
        ("q[c],0)/65536", "q[c],0)/(256*a.length)"),
        (
            "Each subject contributes",
            "Compare changes to the inferred contrasts and setting using the method selector. Each subject contributes",
        ),
    ]
    for a, b in changes:
        if a not in template:
            raise ValueError("Editor template mismatch " + a)
        template = template.replace(a, b)
    return template.replace("__SOLVER__", solver).replace(
        "__DATA__", payload.replace("<", r"\u003c")
    )


if __name__ == "__main__":
    studio.main(builder=export, planner=row, description=__doc__)
