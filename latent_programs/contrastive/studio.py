"""Choose an estimate, inspect the input evidence and bend its actual cells."""

import argparse
import json
from base64 import b64encode
from pathlib import Path

import numpy as np

from elastic.editor import attach
from recurrence import studio

from .data import CACHE, ROOT
from .shape import MODELS, controls

TITLES = ("Previous", "All photos", "Exclusion")

NOTE = """
<style>
#evidence {border-top:1px solid #acbcb7;padding-top:14px;margin-top:20px}
#why table {width:100%;border-collapse:collapse;margin:8px 0 14px;font-size:13px;font-variant-numeric:tabular-nums}
#why td, #why th {padding:5px 0;text-align:left;border-bottom:1px solid #e0e4dc}
#why td:nth-child(n+3),#why th:nth-child(n+3){text-align:right}
#why .selection {margin-top:14px}
#why .outlines{display:flex;gap:7px;margin:9px 0}
#why .outline {flex:1 1 0;min-width:0;text-align:center;background:#edf1ee;border:1px solid transparent;border-radius:5px;padding:4px 0}
#why .outline.active {border-color:#105e52;background:#e4f1eb}
#why canvas {display:block;width:74px;max-width:100%;height:auto;margin:0 auto;box-shadow:none;background:none;border:none;image-rendering:pixelated}
#why small {font-size:12px}
</style>
<div id="evidence">
<strong>Which observations shaped the outline?</strong>
<small>These are the fitted shapes before edits. All three use the same photos.
Exclusion removes references that also mention the competing word, when two independent references can remain.</small>
<div id="why"></div>
<small>Counts show references kept / available under Exclusion. A word can be missing from the narration even when the object is present.</small>
</div>"""


def write(
    rows,
    folder,
    custom=False,
    *,
    models=MODELS,
    control=controls,
    titles=TITLES,
    gesture=False,
    edge=False,
):
    trace = {
        (k, w): x for k, w, x in json.loads((ROOT / "sources-pools.json").read_bytes())
    }
    ref = {}
    source_root = models[-1].ROOT
    for phase in ("base", "lessons"):
        ref.update(json.loads((source_root / (phase + "-sources.json")).read_bytes()))
    motion = []
    audit = []
    for _, _, prompt, seed, _ in rows:
        variants = [list(control(prompt, seed, i)) for i in range(3)]
        entry = []
        for subjects in zip(*variants, strict=True):
            word, k, *_ = subjects[-1]
            assert all(row[:2] == (word, k) for row in subjects)
            silhouettes = []
            for m in models:
                solid = m.vocabulary()[word][k][0][..., 7] >= 16
                silhouettes.append(b64encode(np.packbits(solid).tobytes()).decode())
            sources = []
            for j, uid in enumerate(ref[word][k]["sources"]):
                d = trace[uid, word]
                sources.append([uid, d["rival"], d["target_counts"], d["rival_counts"]])
                if gesture:
                    sources[-1].append(ref[word][k]["gesture_area"][j])
                if edge:
                    sources[-1].extend(ref[word][k]["boundary_edits"][j])
            entry.append([word, k, silhouettes, sources])
        audit.append(entry)
        motion.append(
            [
                [
                    [*center.tolist(), nodes.tolist(), [1 / 3] * 3]
                    for _, _, _, nodes, center in bank
                ]
                for bank in variants
            ]
        )
    path = studio.write(rows, folder, custom, labels=titles)
    attach(path, manual=motion, by_fit=True)
    html = path.read_text()
    script = (
        "const audit="
        + json.dumps(audit, separators=(",", ":"))
        + ";\n"
        + Path(__file__).with_name("context.js").read_text()
    )
    note = NOTE
    if gesture:
        note = note.replace(
            "Counts show",
            "Gesture area uses the spatial refinement only for traces covering less than 6.25% of the photo. An asterisk marks a refinement. Counts show",
        )
        script = (
            script.replace("['Previous','All photos','Exclusion']", json.dumps(titles))
            .replace("'Subject','Rival']", "'Subject','Rival','Area']")
            .replace("[key,v,t,r]", "[key,v,t,r,a]")
            .replace(
                "summary(r)]", "summary(r), (100*a).toFixed(2)+'%'+(a<1/16?'*':'')]"
            )
        )
    if edge:
        note = note.replace(
            "Counts show",
            "The last column shows the number of cells added and removed in the Edge rule at 32 × 32. Subject and rival counts show",
        )
        script = (
            script.replace("['Previous','All photos','Exclusion']", json.dumps(titles))
            .replace("'Subject','Rival']", "'Subject','Rival','Edge']")
            .replace("[key,v,t,r]", "[key,v,t,r,add,cut]")
            .replace("summary(r)]", "summary(r), '+'+add+' / −'+cut]")
        )
    for before, after in [
        ('<output id="diff"></output>', '<output id="diff"></output>' + note),
        ("const list=$('trial');", script + "\nconst list=$('trial');"),
        (
            "    cases.current=scene;",
            "    explainTrial(index);\n    cases.current=scene;",
        ),
        (
            "function draw(){",
            "function draw(){\n $('evidence').hidden=$('case').value!=='current';",
        ),
        ("Subject fit <select", "Boundary rule <select"),
    ]:
        assert html.count(before) == 1
        html = html.replace(before, after)
    path.write_text(html)
    return path


def programs(prompt, seed):
    return studio.programs(prompt, seed, MODELS)


def build(prompts, seed=23, folder=CACHE):
    return studio.build(prompts, seed, folder, planner=programs, writer=write)


def main(make=build):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=Path("studio"))
    args = parser.parse_args()
    try:
        print(make(args.prompts, args.seed, args.out).resolve())
    except ValueError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
