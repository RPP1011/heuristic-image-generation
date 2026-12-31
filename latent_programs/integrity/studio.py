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

TITLES = ("Previous", "Shifted RGB", "Aligned RGB")


def programs(prompt, seed):
    return studio.programs(prompt, seed, MODELS)


def evidence(record, i):
    if i == 0:
        data_rows = [
            [uid, score, None, None, None]
            for uid, score in zip(record["sources"], record["scores"], strict=True)
        ]
    else:
        data_rows = [
            [
                uid,
                d["previous"],
                d["increments"][1],
                d["measures"][5 + i],
                score,
            ]
            for uid, d, score in zip(
                record["sources"],
                record["evidence"],
                record["scores"],
                strict=True,
            )
        ]
    return data_rows


def write(
    rows,
    folder,
    custom=False,
    *,
    models=MODELS,
    ctrl=controls,
    titles=TITLES,
    describe=evidence,
    custom_note=None,
    headers=None,
):
    photos = []
    for model in models:
        sources = {}
        for name in ["base", "lessons"]:
            sources.update(
                json.loads((model.ROOT / (name + "-sources.json")).read_bytes())
            )
        photos.append(sources)
    audit = []
    motion = []
    for _, _, prompt, seed, _ in rows:
        banks = [list(ctrl(prompt, seed, i)) for i in range(3)]
        info = []
        for subjects in zip(*banks, strict=True):
            w, k, *_ = subjects[0]
            assert all(t[:2] == (w, k) for t in subjects)
            silhouettes = []
            sources = []
            for i, (m, data) in enumerate(zip(models, photos, strict=True)):
                solid = m.vocabulary()[w][k][0][..., 7] >= 16
                silhouettes.append(b64encode(np.packbits(solid).tobytes()).decode())
                record = data[w][k]
                data_rows = describe(record, i)
                sources.append(data_rows)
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
    p = studio.write(rows, folder, custom, labels=titles)
    attach(p, manual=motion, by_fit=True)
    note = (
        NOTE.split("<strong>")[0]
        + """<strong>Which source supplies the outline?</strong>
<small>All three use the same masks. Shifted RGB measures a contour over displaced colors. Aligned RGB measures the actual color change.</small>
<div id="why"></div>
<small>A sets the registration frame and receives 62% of shape evidence. B receives 22% and C receives 16%. Total adds the base score, shape adjustment and eight times the boundary response. Similarity also affects grouping. The silhouettes show fitted poses before edits.</small>
</div>"""
    )
    script = Path("contrastive/context.js").read_text().split("    const table=")[0]
    script = (
        "const audit="
        + json.dumps(audit, separators=(",", ":"))
        + ";\n"
        + script.replace("['Previous','All photos','Exclusion']", json.dumps(titles))
        + """
    const table=element('table',null,block),head=element('tr',null,table);
    for(const label of ['Photo','Base','Shape','Edge','Total'])element('th',label,head);
    for(const [i,[k,v,r,e,t]] of sources[+$('fit').value].entries()){
      const row=element('tr',null,table);
      for(const text of ['ABC'[i]+' · '+k,...[v,r,e,t].map(x=>x===null?'—':x.toFixed(2))])element('td',text,row);
    }
  }
}
"""
    )
    if custom_note is not None:
        note = NOTE.split("<strong>")[0] + custom_note
    if headers is not None:
        script = script.replace(
            "['Photo','Base','Shape','Edge','Total']", json.dumps(headers)
        )
    page = p.read_text()
    for old, new in [
        ("Compare learned boundaries", "Where does the outline come from?"),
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
