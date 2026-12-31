"""Explore all three fits on the same prompt. Offline generation from the real programs."""

import argparse
import re
from pathlib import Path

from gestures.inspect import export
from layout import contact
from quality.inspect import compact

from . import fixed, generate
from .data import CACHE

MODELS = (contact, fixed, generate)


def programs(prompt, seed, models=MODELS):
    states = [m.plan(prompt, seed) for m in models]
    base = states[0]["groups"][0]
    assert all(z["groups"][0] == base for z in states)
    assert all(
        {k: v for k, v in z.items() if k != "groups"}
        == {k: v for k, v in states[0].items() if k != "groups"}
        for z in states
    )
    return states


def encode(item, states):
    rows = [states[0]["groups"][0]]
    for z in states:
        rows.extend(z["groups"][1:])
    packed = {**states[0], "groups": rows}
    return compact(item, planner=lambda *_: packed)


def write(rows, folder, custom=False, *, labels=None):
    export(generate.plan, folder, rows=rows)
    path = folder / "scenes.html"
    page = path.read_text()

    def replace(old, new):
        nonlocal page
        assert page.count(old) == 1, old
        page = page.replace(old, new)

    replace(">6000)", ">8704)")
    replace("Explore shape and light", "Explore the learned shapes")
    replace(
        '<small id="number"></small>',
        """<small id="number"></small>
<label class="row">Subject fit <select id="fit"><option value="2">Structure and regrouping</option><option value="1">Structure alone</option><option value="0">Previous</option></select></label>
<small>The background stays fixed. Changing fits or prompts resets edits. Save JSON to keep a hand-edited program.</small>""",
    )
    replace(
        "    for(const group of scene.groups){",
        """    const n=(scene.groups.length-1)/3;
    const offset=1+n*Number($('fit').value);
    scene.groups=[scene.groups[0],...scene.groups.slice(offset,offset+n)];
    for(const group of scene.groups){""",
    )
    replace(
        "selectTrial(0);",
        """$('fit').onchange=()=>selectTrial(Number(list.value));
selectTrial(0);""",
    )
    if labels is not None:
        from html import escape

        previous = ("Previous", "Structure alone", "Structure and regrouping")
        for i, (old, label) in enumerate(zip(previous, labels, strict=True)):
            replace(
                f'<option value="{i}">{old}</option>',
                f'<option value="{i}">{escape(label)}</option>',
            )
    if custom:
        replace("Frozen prompt and seed", "Prompt and seed")
        replace("All 520 frozen scenes in the new study.", "Your selected prompts.")
        replace(
            "base:'Original vocabulary'",
            "custom:'Custom prompt',base:'Original vocabulary'",
        )
        if len(rows) == 1:
            for k in ("prev", "next"):
                replace(f'<button id="{k}"', f'<button style="display:none" id="{k}"')
    path.write_text(page)
    return path


def build(prompts, seed=23, folder=CACHE, *, planner=programs, writer=write):
    if not 0 <= seed < 2**32:
        raise ValueError("Choose a seed from 0 to 4294967295")
    if not prompts:
        raise ValueError(
            "Supply a quoted prompt or use recurrence.render for the full suite"
        )
    rows = []
    for i, prompt in enumerate(prompts, 1):
        words = re.findall("[a-z]+", prompt.lower())
        item = (f"scene {i}", ("custom", words, seed))
        rows.append(encode(item, planner(" ".join(words), seed)))
    return writer(rows, folder, True)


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
