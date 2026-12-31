"""Five backgrounds per scene. Store only one copy of the identical subjects."""

import base64

import numpy as np

from discovery.geometry import body
from gestures.inspect import export
from referents.generate import plan as earlier

from . import generate, guided, mean, uniform
from .data import CACHE


def pack(group):
    # Reconstruction of the grid coordinates is exact for either pitch.
    rows = group["parts"]
    step = 8 if len(rows) == 1024 else 4
    assert len(rows) == (256 // step) ** 2 and group == body(128, 128, rows)
    assert all(
        p["width"] == p["height"] == step
        and p["opacity"] == 31
        and p["angle"] == 0
        and p["x"] == i * step % 256 + step // 2 - 128
        and p["y"] == i // (256 // step) * step + step // 2 - 128
        for i, p in enumerate(rows)
    )
    coeff = np.array([[p["type"], *p["rgb"], *p["gain"]] for p in rows], "int8")
    return base64.b64encode(coeff.tobytes()).decode()


def compact(prompt, seed):
    original = earlier(prompt, seed)
    options = {}
    for name, fn in [
        ("previous", earlier),
        ("mean", mean.plan),
        ("sample", generate.plan),
        ("uniform", uniform.plan),
        ("guided", guided.plan),
    ]:
        state = fn(prompt, seed) if name != "previous" else original
        assert state["groups"][1:] == original["groups"][1:]
        options[name] = pack(state["groups"][0])
    original["groups"][0] = body(128, 128, [])
    original["backdrops"] = options
    return original


def build(folder=CACHE, *, rows=None):
    export(compact, folder, rows=rows)
    path = folder / "scenes.html"
    page = path.read_text()

    def replace(source, target):
        nonlocal page
        assert page.count(source) == 1, source
        page = page.replace(source, target)

    replace("Explore shape and light", "Explore the surroundings")
    replace(">6000)", ">8704)")
    replace(
        '<small id="number"></small>',
        """<small id="number"></small>
<fieldset id="backdrops" style="border:1px solid #adc2b6;border-radius:8px;display:flex;flex-wrap:wrap;gap:6px"><legend>Replace background</legend>
<button id="previous">Previous</button>
<button id="mean">Mean</button>
<button id="sample">Sample</button>
<button id="uniform">Uniform</button>
<button id="guided">Guided</button>
</fieldset>
<small>Scenes start with Guided. Only the background resets when you switch. Subject edits stay in place. Use Undo to restore the previous background.</small>""",
    )
    replace(
        '<output id="diff">',
        """<label class="row"><input type="checkbox" id="direct">Keep 8-bit projected color</label><output id="diff">""",
    )
    replace(
        "function draw(){",
        """function draw(){
 $('direct').checked=z.readout==='rgb8';
 $('backdrops').disabled=$('case').value!=='current';""",
    )
    replace(
        "    cases.current=scene;",
        """    choices=scene.backdrops;
    delete scene.backdrops;
    scene.groups[0].parts=unpack(choices.guided);
    cases.current=scene;""",
    )
    replace(
        "selectTrial(0);",
        """let choices={};
function unpack(bits){
 const a=Int8Array.from(atob(bits),c=>c.charCodeAt(0));
 const n=a.length/7, step=n===1024?8:4, width=256/step;
 return Array.from({length:n},(_,i)=>{
  const j=7*i;
  return {type:a[j],x:i%width*step+step/2-128,y:Math.floor(i/width)*step+step/2-128,
   width:step,height:step,angle:0,rgb:[a[j+1],a[j+2],a[j+3]],gain:[a[j+4],a[j+5],a[j+6]],opacity:31};
 });
}
for(const key of ['previous','mean','sample','uniform','guided']){
 $(key).onclick=()=>{
  historyStep();
  const g=structuredClone(cases.current.groups[0]);
  g.parts=unpack(choices[key]);
  z.groups[0]=g;
  if(+$('gi').value===0)parts();
  else ui();
 };
}
$('direct').onchange=()=>{
 historyStep();
 if($('direct').checked)z.readout='rgb8';
 else delete z.readout;
 draw();
};
selectTrial(0);""",
    )
    replace(
        "z=undoStack.pop();ui()",
        """z=undoStack.pop();if(+$('gi').value===0)parts();else ui()""",
    )
    if rows is not None:
        replace("Frozen prompt and seed", "Prompt and seed")
        replace("All 520 frozen scenes in the new study.", "Your prompts and seed.")
        replace("About this study", "About these scenes")
        replace(
            "base:'Original vocabulary'",
            "custom:'Custom prompt',base:'Original vocabulary'",
        )
        if len(rows) == 1:
            for key in ("prev", "next"):
                replace(
                    f'<button id="{key}"', f'<button style="display:none" id="{key}"'
                )
    path.write_text(page)


if __name__ == "__main__":
    build()
