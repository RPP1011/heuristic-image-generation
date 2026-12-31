"""Export all 520 materialized scenes and their alternate background groups."""

from pathlib import Path

from quality.inspect import export

from .focus import defocus
from .generate import plan

FOLDER = Path("cache/contours")


def packaged(prompt, seed):
    # The last group travels inside the compressed record. Remove it on
    # import so only the active groups ever reach decode or the JSON export.
    z = plan(prompt, seed)
    z["groups"].append(defocus(z["groups"][0]))
    return z


def build():
    export(packaged, FOLDER)
    path = FOLDER / "scenes.html"
    page = path.read_text()
    page = page.replace(
        "cases.current=scene;", "softContext=scene.groups.pop();cases.current=scene;"
    )
    page = page.replace(
        '<output id="diff">',
        """<div id="lighting">
    <small>Replace the background only</small>
    <div class="row"><button type="button" id="soft">Defocused</button><button type="button" id="sharp">Original</button></div></div>
    <output id="diff">""",
    )
    page = page.replace(
        "$('correction').onchange=",
        """let softContext;
    function replaceContext(source){
      if($('case').value!=='current')return;
      historyStep();
      z.groups[0]=structuredClone(source);
      ui();
    }
    $('sharp').onclick=()=>replaceContext(cases.current.groups[0]);
    $('soft').onclick=()=>replaceContext(softContext);
    $('correction').onchange=""",
    )
    page = page.replace(
        "function draw(){",
        "function draw(){\n $('lighting').hidden=$('case').value!=='current';",
    )
    assert "softContext=scene.groups.pop()" in page
    path.write_text(page)


if __name__ == "__main__":
    build()
