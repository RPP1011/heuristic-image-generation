"""Compare three generators and inspect the three observations behind each subject."""

import json
from base64 import b64encode
from pathlib import Path

import numpy as np

from contrastive.studio import NOTE, main
from elastic.editor import attach
from recurrence import studio

from .data import CACHE
from .shape import MODELS, controls

TITLES = ("Previous", "New region", "New group")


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
            for i, (m, data) in enumerate(zip(MODELS, photos, strict=True)):
                solid = m.vocabulary()[w][k][0][..., 7] >= 16
                silhouettes.append(b64encode(np.packbits(solid).tobytes()).decode())
                record = data[w][k]
                # For the baseline, show what the new rule would withhold
                # from those same inputs. The baseline itself has no removals.
                info_row = photos[max(1, i)][w][k]
                assert record["sources"] == info_row["sources"]
                sources.append(
                    [
                        [p, claim[2], claim[3] if i else 0.0, claim[4]]
                        for p, claim in zip(
                            record["sources"], info_row["claims"], strict=True
                        )
                    ]
                )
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
        + """<strong>What does each gesture claim?</strong>
<small>New region can remove sites claimed by other words. New group also changes which observations contribute. Outlines show the learned pose before manual edits.</small>
<div id="why"></div>
<small>Speech rewards early, repeated mentions. Contested is the proposed fraction to withdraw on the 32 × 32 grid. The previous fit withdraws none. The words are alternative explanations, not verified object labels.</small>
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
    for(const label of ['Photo','Speech','Contested','Other words'])element('th',label,head);
    for(const [i,[k,v,r,others]] of sources[+$('fit').value].entries()){
      const row=element('tr',null,table);
      for(const text of ['ABC'[i]+' · '+k,v.toFixed(2),Math.round(100*r)+'%',others.join(', ')||'—'])element('td',text,row);
    }
  }
}
"""
    )
    page = p.read_text()
    for old, new in [
        ("Compare learned boundaries", "Which gestures shape the subject?"),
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
