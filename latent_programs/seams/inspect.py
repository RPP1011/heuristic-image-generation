"""Explore the two complete fits, rendering precision and surface lighting offline."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from discovery.review import tasks
from gestures.inspect import export
from quality.inspect import compact

from . import aligned, generate

FOLDER = Path("cache/seams")


def build(aligned=aligned, generate=generate, folder=FOLDER, *, labels=None):
    export(aligned.plan, folder)
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = pool.map(
            partial(compact, planner=generate.plan), tasks().items(), chunksize=4
        )
        other = {key: bits for key, _, _, _, bits in records}
    assert other.keys() == tasks().keys()
    path = folder / "scenes.html"
    page = path.read_text()

    def substitute(a, b):
        nonlocal page
        assert page.count(a) == 1, a
        page = page.replace(a, b)

    substitute("Explore shape and light", "Explore object boundaries")
    substitute(
        '<small id="number"></small>',
        """<small id="number"></small>
<label class="row">Alignment <select id="align"><option value="local">Video landmarks</option><option value="global">Original alignment</option></select></label>
<small>Changing the alignment reloads the selected scene and clears edits.</small>""",
    )
    substitute(
        "const list=$('trial');",
        "const original="
        + json.dumps(other, separators=(",", ":"))
        + ";\nconst list=$('trial');",
    )
    substitute(
        "atob(packed)", """atob($('align').value==='local'?packed:original[key])"""
    )
    substitute(
        '<output id="diff">',
        """<label class="row"><input type="checkbox" id="direct">Keep 8-bit projected color</label><output id="diff">""",
    )
    substitute(
        "function draw(){",
        """function draw(){
 $('direct').checked=z.readout==='rgb8';""",
    )
    substitute(
        "selectTrial(0);",
        """$('align').onchange=()=>selectTrial(Number(list.value));
$('direct').onchange=()=>{
 historyStep();
 if($('direct').checked)z.readout='rgb8';
 else delete z.readout;
 draw();
};
selectTrial(0);""",
    )
    if labels:
        for source, target in labels.items():
            substitute(source, target)
    path.write_text(page)


if __name__ == "__main__":
    build()
