"""Compare encoder hypotheses and remove or move regions before solving."""

from confluence import studio
from harmonics.studio import page

from .data import MODES
from .generate import constraints


def row(prompt, seed, mode):
    base = studio.row(prompt, seed, "light")
    variants = {}
    for name in MODES:
        p, m = constraints(prompt, seed, mode=name)
        assert base["meta"]["entities"] == m["entities"]
        variants[name] = p["nodes"]
    base["problem"] = {**p, "nodes": []}
    base["variants"] = variants
    return base


def export(prompts=(), seed=1049):
    html = page([row(p, seed, "light") for p in prompts or studio.EXAMPLES])
    start = html.index('<select id="method"')
    end = html.index("</small>", start)
    html = (
        html[:start]
        + """<select id="encoder" aria-label="Outline estimator">
    <option value="previous">1 · Original outline</option>
    <option value="local">2 · Local contour</option>
    <option value="aligned">3 · Aligned votes</option>
    <option value="leader" selected>4 · Change leader</option>
    </select><small>Changing the estimate resets edits."""
        + html[end:]
    )
    for source, change in [
        ("Explore scene detail", "Explore object outlines"),
        ("Spatial detail study", "Outline study"),
        (
            "Compare changes to the inferred contrasts and setting using the method selector.",
            "Choose an outline estimate. Select Linked region to move or remove a group of points.",
        ),
        ("harmonics.studio", "perimeter.studio"),
        (
            "problem.method=$('method').value;",
            "problem.nodes=clone(row.variants[$('encoder').value]);",
        ),
        (
            "if(['prior','detail'].includes(problem.method))problem.ambient=clone(row.coarse);",
            "",
        ),
        ("$('method')", "$('encoder')"),
        (
            '<small id="rid"></small>',
            '<small id="rid"></small><button id="remove">Remove region</button>',
        ),
        (
            "$('rid').textContent=",
            """$('remove').hidden=mode()!=='region';
            $('remove').disabled=!g.points.some(q=>q[2]!==p[2]);
            $('rid').textContent=""",
        ),
        (
            "$('undo').onclick=",
            """$('remove').onclick=()=>{
          const id=sample()[2],keep=node().points.filter(q=>q[2]!==id);
          if(keep.length && mode()==='region'){push();node().points=keep;point=0;refresh()}
        };
        $('undo').onclick=""",
        ),
    ]:
        if source not in html:
            raise ValueError("Editor template mismatch " + source)
        html = html.replace(source, change)
    return html


if __name__ == "__main__":
    studio.main(builder=export, planner=row, description=__doc__)
