"""Attach the three-weight control to the offline trial viewer."""

from pathlib import Path


def attach(path, *, manual=None, by_fit=False):
    page = path.read_text()

    def replace(a, b):
        nonlocal page
        assert page.count(a) == 1, a
        page = page.replace(a, b)

    if by_fit:
        replace("Explore the learned shapes", "Compare learned boundaries")
    elif manual is None:
        replace("Explore the learned shapes", "Bend a learned shape")
    else:
        replace(
            "Move a region and compare materials", "Bend a shape and compare materials"
        )
    replace(
        "Choose Move region and drag a subject detail. The highlighted cells share a motion-based binding.",
        "Choose a subject and use the triangle below its image to change its shape. Move region edits linked cells together.",
    )

    script = Path("elastic/bend.js").read_text()
    if manual is None:
        replace("(scene.groups.length-1)/3", "(scene.groups.length-1)/2")
        replace("1+n*Number($('fit').value)", "1+n*Math.min(1,Number($('fit').value))")
        expansion = "expandBends(scene);"
    else:
        # Material variants may share fields. Otherwise index them by fit.
        # Begin unbent and edit only on request.
        import json

        script = (
            "const motions="
            + json.dumps(manual, separators=(",", ":"))
            + ";\n"
            + script
        )
        expansion = "expandBends(scene, motions[index]);"
        if by_fit:
            expansion = "expandBends(scene, motions[index][Number($('fit').value)]);"
    replace(
        "    cases.current=scene;", "    " + expansion + "\n    cases.current=scene;"
    )
    replace("function draw(){", "function draw(){\n refreshBend();")
    replace(
        '<label class="row"><input type="checkbox" id="correction">',
        """<div id="bend" hidden style="border-top:1px solid #c6cec4;margin-top:18px;padding-top:12px">
<strong>Shape of the selected subject</strong>
<small id="sourceMix"></small>
<div class="row" style="align-items:center">
<svg id="triangle" aria-label="Set a mixture of three displacements" viewBox="-20 -21 200 173" style="width:41%;max-width:182px;cursor:crosshair;touch-action:none">
<path d="M0 134 L80 0 L160 134 Z" stroke="#245c57" stroke-width="2" fill="#d6e6e1"/>
<path d="M0 134 L120 67 M80 0 V134 M160 134 L40 67" stroke="#9caeaa" stroke-dasharray="3 3"/>
<g text-anchor="middle" fill="#073c36" font-size="13" font-weight="bold"><text x="-8" y="147">A</text><text x="80" y="-9">B</text><text x="168" y="147">C</text></g>
<circle id="point" r="6" fill="#f7a445" stroke="#89541b" stroke-width="1.5"/></svg>
<div><small>Click or set relative weights.</small>
<div class="row" id="coeffs" style="gap:5px"></div>
<button id="applyBend" style="margin-top:6px">Apply shape</button></div></div>
<small>Replaces this subject’s cell positions and corners. Keeps parent transforms, materials and other groups. Undo restores the previous state.</small>
</div><label class="row"><input type="checkbox" id="correction">""",
    )
    replace(
        "const list=$('trial');",
        script + "\nconst list=$('trial');",
    )
    path.write_text(page)
    return path
