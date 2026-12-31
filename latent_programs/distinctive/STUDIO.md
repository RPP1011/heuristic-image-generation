# Compare and edit the three generators

Run in the unpacked directory or in `latent_programs/` in the repository,
using Python 3.12. After installing dependencies the planner and renderer
work offline without access to photographs or evaluation data.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m distinctive.studio 'elephant' 'guitar' 'cup above pizza' 'cup below pizza' --seed 319 --out collection
python3 -m distinctive.generate 'cup above pizza' --seed 319 --out drawing
python3 -m distinctive.fixed 'cup above pizza' --seed 319 --out generic
python3 -m recurrence.generate 'cup above pizza' --seed 319 --out previous
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **collection/scenes.html** in a recent browser. Pick a prompt and
a **Subject fit**. **Previous** uses the earlier observation groups.
**Isolation** favors larger, better separated regions. **Word evidence**
also considers how much more often their features recur with the word
than in a general reference set. The setting stays the same for each
prompt and seed. The result often confuses a part of the scene with
the object being named.

Use **Move region** for a group of linked cells. Type an exact coordinate
or drag. Choose **One part** to move or bend a single cell with its
corners, **Parent group** to move the whole subject or **Shared type**
to change every occurrence of one primitive. The group labels count the
background as group 1. Choose **Changed pixels only** to inspect the effect.

**Undo** restores the previous state. **Save JSON** before switching
prompts or fits, which reset edits. **Open JSON** restores an edited
program. You can also render it with the last Python command above.

Use one known term, or two with **left of**, **right of**, **above** or
**below** and an unsigned 32-bit seed.

[Study, evidence and failures](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/distinctive)

## Compare colors without losing an edit

The local material experiment holds the geometry and the observation
groups fixed. In the second editor, start with **Foreground** or
**Local evidence**, move a linked region, then switch material using
the buttons below the picture. They replace each cell's material and
preserve its edited coordinates. **Undo** restores the previous material.
A shared type edit locks switching until you undo or reset.

```bash
python3 -m distinctive.surface.studio 'elephant' 'guitar' 'cup above pizza' 'cup below pizza' --seed 319 --out color-study
python3 -m distinctive.surface.fixed 'cup above pizza' --seed 319 --out support
python3 -m distinctive.surface.generate 'cup above pizza' --seed 319 --out color
python3 -m discovery.editor --state color/state.json --png replay-color.png
```

Open **color-study/scenes.html**. The first fit shows the region mixture
before local reweighting. The other two fits compare contributions from
likely foreground positions with and without evidence specific to the
spoken term.

## Bend a subject and compare its material

In **color-study/scenes.html**, select a subject group. Choose a point
in the triangle or set A, B and C. Click **Apply shape**. A through C
refer to the displacements from the three observations in order.
The initial shape is unbent. Equal weights are the initial proposal.
Applying another bend replaces the selected subject's cell coordinates
and corners, including earlier hand movements of those cells. It keeps
the other subjects, materials and group transforms. You can change
materials after bending. **Undo** reverses one action at a time. Save
the actual coordinates as JSON to replay outside the editor.

To do the same from Python, use nonnegative weights adding to one,
a subject index starting at 1, and material 0 for Region mixture, 1
for Foreground or 2 for Local evidence.

```bash
python3 -m distinctive.surface.shape 'cup above pizza' --seed 319 --mix 0.2 0.65 0.15 --subject 2 --material 2 --out bent
python3 -m discovery.editor --state bent/state.json --png replay-bent.png
```

Manual changes can introduce overlap or clipping. No shape edits are
active in the frozen generation results.
