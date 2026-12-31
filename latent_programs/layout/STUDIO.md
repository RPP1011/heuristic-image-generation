# Generate and hand edit pairs

Use Python 3.12 from the extracted directory or from `latent_programs/`
in the repository. Only installation requires network access.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m layout.studio 'boat above cat' 'boat below cat' --seed 23 --out pairs
python3 -m layout.generate 'boat above cat' --seed 23 --out drawing
python3 -m layout.contact 'boat above cat' --seed 23 --out separate
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **pairs/scenes.html** in a recent browser. Arrows switch between
prompts and reset edits. Start with **Joint**. The highlighted buttons
show which settings match both subjects' position and scale. Two can
match at once.

| Button | How the positions and sizes are chosen |
| --- | --- |
| Gesture | Prior estimate from the spread of pointing |
| Mean | Mean layout and new scale estimates from shared photos |
| Shuffled | Sample a layout with its relative size reassigned |
| Joint | Sample the layout and relative size together |
| Separate | Move the two subjects apart along the prompt axis if needed and space permits |

Try `python3 -m layout.studio 'cake left of tie' 'cake right of tie' --seed 647 --out collision`
for a case with strong overlap. The **Separate** setting uses the
original geometry. After a manual edit it still recalls those stored
positions. Move a parent to translate its descendants. Select a
region to adjust its parts together. Changing the layout resets
positions and sizes of both parents and keeps rotations and local
part edits. Undo, save the state as JSON or save a PNG from the
shared renderer. **Open JSON** reloads a program for editing. Layout
presets are available on the original prompt.

Supply one or more quoted pairs with a known term on each side of
*left of*, *right of*, *above* or *below*. Use a seed from 0 through
4294967295. Use a new output folder for each run to keep earlier files.
The Python generator also accepts a single term like `bridge`. The archive
includes code and weights for new prompts. The full repository adds
the 200 default pair prompts when no arguments are given to
`python3 -m layout.studio`.

The model often draws the wrong object or fragments and leaves them
floating. Lighting and surface detail are limited.
[All images and results](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/layout)
include the failed comparison with shuffled sizes.
