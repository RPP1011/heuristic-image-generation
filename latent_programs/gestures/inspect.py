"""Same offline editor with an optional light field linked to subject geometry."""

import json
from pathlib import Path

from affinity.inspect import build

from .generate import plan
from .light import parameters

FOLDER = Path("cache/gestures")


def export(planner, folder, *, rows=None):
    build(planner, folder, rows=rows)
    path = folder / "scenes.html"
    page = path.read_text().replace("Move a learned region", "Explore shape and light")
    page = page.replace(
        '<output id="diff">',
        """<label class="row"><input type="checkbox" id="surface">Use learned surface lighting</label>
<div class="row" id="lamps" style="display:none"><label>Near <input type="number" id="near" min="-4096" max="4096" step="1"></label>
<label>Wide <input type="number" id="wide" min="-4096" max="4096" step="1"></label></div>
<small>Lighting follows the bottom of each subject. Negative values darken the surface. Use Changed pixels only to see its extent.</small>
<output id="diff">""",
    )
    page = page.replace(
        "function draw(){",
        """function draw(){
 $('surface').checked=!!z.surface;
 $('lamps').style.display=z.surface?'flex':'none';
 if(z.surface){$('near').value=z.surface[0];$('wide').value=z.surface[1]}""",
    )
    page = page.replace(
        "selectTrial(0);",
        """
$('surface').onchange=()=>{
 historyStep();
 if($('surface').checked)z.surface=DEFAULTS;
 else delete z.surface;
 draw();
};
['near','wide'].forEach((id,i)=>$(id).onchange=()=>{
 historyStep();
 z.surface[i]=clamp(Math.round(Number($(id).value)),-4096,4096);
 draw();
});
selectTrial(0);
""".replace("DEFAULTS", json.dumps(parameters())),
    )
    path.write_text(page)


if __name__ == "__main__":
    export(plan, FOLDER)
