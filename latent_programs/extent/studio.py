"""Compare three estimates in the shared editable geometry decoder."""

import argparse
from pathlib import Path

from recurrence import generate as previous
from recurrence import studio

from . import generate, shape
from .data import CACHE

MODELS = (previous, shape, generate)
TITLES = ("Previous structure", "Constrain size", "Also integrate edges")


def add_controls(path):
    """Keep geometry edits in place while comparing two surface estimates."""
    html = path.read_text()

    def replace(old, new):
        nonlocal html
        assert html.count(old) == 1
        html = html.replace(old, new)

    replace("Explore the learned shapes", "Edit a shape and compare surfaces")
    replace(
        "The background stays fixed. Changing fits or prompts resets edits. Save JSON to keep a hand-edited program.",
        "Changing the starting fit or scene resets edits. Save JSON to keep them.",
    )
    replace("Subject fit <select", "Starting fit <select")
    replace(
        '<output id="diff"></output>',
        """
<div id="material" hidden>
<div class="row"><button id="applyPrior">Original color</button><button id="applyGradient">Integrated edges</button></div>
<small>Apply either material to all subjects while keeping your geometry. Undo reverses the change. Shared type edits lock the material.</small>
</div>
<output id="diff"></output>""",
    )
    replace(
        "let token=0;",
        """let token=0,swatches=null;
function repaint(which){
 if(!swatches || $('case').value!=='current' || Object.keys(z.shared).length)return;
 const groups=swatches[which];
 historyStep();
 for(let i=1;i<z.groups.length;i++){
   for(const [k,node] of z.groups[i].parts.entries()){
     const data=groups[i-1].parts[k];
     node.type=data[0];node.rgb=data.slice(6,9);node.gain=data.slice(9,12);
   }
 }
 $('compare').value='edited';
 ui();
}
$('applyPrior').onclick=()=>repaint(0);
$('applyGradient').onclick=()=>repaint(1);""",
    )
    replace(
        "  const generation=++token;",
        """  const generation=++token;
  swatches=null;
  $('material').hidden=true;""",
    )
    replace(
        "    const offset=1+n*Number($('fit').value);",
        """    const offset=1+n*Number($('fit').value);
    // Only these fits have identical source ordering, coverage and region IDs.
    if(offset>1)swatches=[1,2].map(k=>structuredClone(scene.groups.slice(1+n*k,1+n*(k+1))));""",
    )
    replace(
        "function draw(){",
        """function draw(){
 $('material').hidden=!swatches || $('case').value!=='current';
 $('applyPrior').disabled=$('applyGradient').disabled=!!Object.keys(z.shared).length;""",
    )
    path.write_text(html)
    return path


def write(rows, folder, custom=False):
    return add_controls(studio.write(rows, folder, custom, labels=TITLES))


def geometry(z):
    def group(g):
        return {
            **g,
            "parts": [
                {k: v for k, v in p.items() if k not in {"rgb", "type", "gain"}}
                for p in g["parts"]
            ],
        }

    return {**z, "groups": [group(g) for g in z["groups"]]}


def programs(prompt, seed):
    states = studio.programs(prompt, seed, MODELS)
    assert geometry(states[1]) == geometry(states[2])
    return states


def build(prompts, seed=23, folder=CACHE):
    return studio.build(prompts, seed, folder, planner=programs, writer=write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=Path("studio"))
    args = parser.parse_args()
    try:
        print(build(args.prompts, args.seed, args.out).resolve())
    except ValueError as e:
        parser.error(str(e))
