"""Build an editable side-by-side scale experiment for arbitrary supported pairs."""

import argparse
import json
import re
from pathlib import Path

from backdrops import mean
from backdrops.generate import vocabulary
from discovery.generate import parse
from gestures.inspect import export
from quality.inspect import compact as encode

from .generate import radii
from .scale import reframe

CACHE = Path("cache/framing")
KEYS = ("x", "y", "width", "height")


def compact(prompt, seed):
    z = mean.plan(prompt, seed)
    words, _ = parse(prompt, vocabulary())
    if len(words) != 2:
        raise ValueError("Supply two known terms joined by a relation")
    values = [radii()[w] for w in words]
    groups = z["groups"][1:]
    settings = {}
    for name, sign in [("prior", 0), ("opposite", -1), ("transfer", 1)]:
        pair = [g.copy() for g in groups]
        if sign:
            reframe(pair, values, sign)
        settings[name] = [{k: g[k] for k in KEYS} for g in pair]
    z["frames"] = settings
    z["radii"] = values
    return z


def jobs(prompts, seed):
    if prompts:
        if not 0 <= seed < 2**32:
            raise ValueError("Choose a seed between 0 and 4294967295")
        for i, prompt in enumerate(prompts, 1):
            yield f"scene {i}", ("custom", re.findall("[a-z]+", prompt.lower()), seed)
    else:
        if not Path("run/discovery/challenge.json").is_file():
            raise ValueError(
                "Supply at least one quoted pair, for example 'boat above cat'"
            )
        from discovery.review import SET, tasks

        index = {(tuple(t), s): k for k, (_, t, s) in tasks().items()}
        for a, r, b, s in SET["pairs"]:
            yield index[(a, r, b), s], ("pair", [a, r, b], s)


def build(folder=CACHE, prompts=(), seed=23):
    return export_layouts(
        folder,
        prompts,
        seed,
        planner=compact,
        title="Compare object sizes",
        choices={
            "prior": "Earlier",
            "opposite": "Opposite",
            "transfer": "Gesture size",
        },
        default="transfer",
        hint="scene.radii.map(v=>(v/4096).toFixed(3)).join(' and ')+' training pointer radii in fractions of the shorter side.'",
    )


def export_layouts(folder, prompts, seed, *, planner, title, choices, default, hint):
    rows = [encode(job, planner=planner) for job in jobs(prompts, seed)]
    export(planner, folder, rows=rows)
    path = folder / "scenes.html"
    page = path.read_text()

    def replace(old, new):
        nonlocal page
        assert page.count(old) == 1, old
        page = page.replace(old, new)

    replace("Explore shape and light", title)
    replace(
        "All 520 frozen scenes in the new study.",
        "Your selected pairs." if prompts else "All 100 pairs in both directions.",
    )
    replace("Frozen prompt and seed", "Prompt and seed")
    replace(
        "base:'Original vocabulary'", "custom:'Custom pair',base:'Original vocabulary'"
    )
    replace(">6000)", ">8704)")
    replace(
        '<small id="number"></small>',
        f"""<small id="number"></small>
<fieldset id="layouts" style="border:1px solid #adc2b6;border-radius:8px;display:flex;flex-wrap:wrap;gap:6px">
<legend>Set position and size</legend>
{"".join(f'<button id="{key}">{label}</button>' for key, label in choices.items())}
</fieldset>
<small id="spans"></small>
<small>Start with {choices[default]}. Highlighted settings match both subjects’ positions and sizes. Switching keeps part edits and rotations.</small>""",
    )
    replace(
        "function draw(){",
        """function draw(){
 $('layouts').disabled=$('case').value!=='current';
 $('spans').textContent=$('layouts').disabled?'':spanText;
 for(const [key,frames] of Object.entries(layouts)){
   const match=!$('layouts').disabled && frames.every((f,i)=>
     Object.entries(f).every(([k,v])=>z.groups[1+i][k]===v));
   $(key).classList.toggle('on',match);
   $(key).setAttribute('aria-pressed',String(match));
 }""",
    )
    replace(
        "    cases.current=scene;",
        f"""    layouts=scene.frames;
    spanText={hint};
    delete scene.frames;
    delete scene.radii;
    delete scene.shift;
    applyLayout(scene,{json.dumps(default)});
    cases.current=scene;""",
    )
    replace(
        "selectTrial(0);",
        """let layouts={},spanText='';
function applyLayout(state,name){
 layouts[name].forEach((frame,i)=>Object.assign(state.groups[1+i],frame));
}
for(const key of CHOICES){
 $(key).onclick=()=>{historyStep();applyLayout(z,key);ui();};
}
selectTrial(0);""".replace("CHOICES", json.dumps(list(choices))),
    )
    if len(rows) == 1:
        for key in ("prev", "next"):
            replace(f'<button id="{key}"', f'<button style="display:none" id="{key}"')
    path.write_text(page)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    try:
        print(build(args.out, args.prompts, args.seed).resolve())
    except ValueError as e:
        parser.error(str(e))
