"""Compare three generators and inspect the three observations behind each subject."""

import json
from base64 import b64encode
from pathlib import Path

import numpy as np

from contrastive.studio import NOTE, main
from elastic.editor import attach
from recurrence import studio

from .data import CACHE, ROOT
from .shape import MODELS, controls

TITLES = ("Previous", "Bounded mesh", "Also regroup")


def programs(prompt, seed):
    return studio.programs(prompt, seed, MODELS)


def write(rows, folder, custom=False):
    photos = []
    for model in MODELS:
        sources = {}
        for name in ["base", "lessons"]:
            sources.update(
                json.loads((model.ROOT / (name + "-sources.json")).read_bytes())
            )
        photos.append(sources)
    with np.load(ROOT / "sources.npz") as f:
        observed = {
            (k, w): [round(float(x[0]), 3), int(x[5]), round(float(x[-1]), 3)]
            for k, w, x in zip(f["ids"], f["words"], f["cues"], strict=True)
        }
    audit = []
    motion = []
    for _, _, prompt, seed, _ in rows:
        banks = [list(controls(prompt, seed, i)) for i in range(3)]
        info = []
        for subjects in zip(*banks, strict=True):
            w, k, *_ = subjects[0]
            assert all(t[:2] == (w, k) for t in subjects)
            silhouettes = []
            sources = []
            for m, data in zip(MODELS, photos, strict=True):
                solid = m.vocabulary()[w][k][0][..., 7] >= 16
                silhouettes.append(b64encode(np.packbits(solid).tobytes()).decode())
                sources.append([[p, *observed[p, w]] for p in data[w][k]["sources"]])
            info.append([w, k, silhouettes, sources])
        audit.append(info)
        motion.append(
            [
                [
                    [*center.tolist(), nodes.tolist(), [1 / 3] * 3]
                    for _, _, _, nodes, center in bank
                ]
                for bank in banks
            ]
        )
    p = studio.write(rows, folder, custom, labels=TITLES)
    attach(p, manual=motion, by_fit=True)
    note = (
        NOTE.split("<strong>")[0]
        + """<strong>How did these observations contribute?</strong>
<small>The first two versions use identical observations. The third also favors separate pointing gestures. The shapes below are the inferred outlines before manual edits.</small>
<div id="why"></div>
<small>Inside measures how much of the timed gesture lands within the estimate. Rivals counts other known nouns. Conflict rises when their gestures also land inside. All estimates can be wrong.</small>
</div>"""
    )
    script = Path("contrastive/context.js").read_text().split("    const table=")[0]
    script = (
        "const audit="
        + json.dumps(audit, separators=(",", ":"))
        + ";\n"
        + script.replace("['Previous','All photos','Exclusion']", json.dumps(TITLES))
        + """
    const table=element('table',null,block),head=element('tr',null,table);
    for(const label of ['Photo','Inside','Rivals','Conflict'])element('th',label,head);
    for(const [i,[k,v,n,conflict]] of sources[+$('fit').value].entries()){
      const row=element('tr',null,table);
      for(const text of ['ABC'[i]+' · '+k,Math.round(100*v)+'%',n,conflict.toFixed(2)])element('td',text,row);
    }
  }
}
"""
    )
    page = p.read_text()
    for old, new in [
        ("Compare learned boundaries", "How three observations form a subject"),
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
        ("Subject fit <select", "Generator <select"),
    ]:
        assert page.count(old) == 1, old
        page = page.replace(old, new)
    p.write_text(page)
    return p


def build(prompts, seed=23, folder=CACHE):
    return studio.build(prompts, seed, folder, planner=programs, writer=write)


if __name__ == "__main__":
    main(build)
