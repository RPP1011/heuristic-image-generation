# One scene grid

Use Python 3.12 in the extracted directory. In the repository, start in
`latent_programs/`. Generation only needs the packaged weights and code.

```bash
python3 -m pip install -r discovery/requirements.txt
python3 -m confluence.studio --serve
```

Open http://127.0.0.1:8765/ on that machine. The planner listens only on
loopback. Ctrl-C closes it. To use the editor without a server, run
`python3 -m confluence.studio` and open `studio.html`. For custom presets
pass one or more quoted prompts to the same command. Every preset
contains the measurements and settings needed to solve the scene on a
local computer. No remote inference, photos, example images or external
JavaScript are required.

## What can I ask for?

```bash
python3 -m confluence.generate --words
python3 -m confluence.generate 'A red airplane above a blue airplane. A small white clock right of the red airplane.' --seed 1049 --out drawing
python3 -m confluence.generate --state drawing/state.json --out replay
cmp drawing/image.png replay/image.png
python3 -m confluence.generate --problem drawing/problem.json --out solved
cmp drawing/image.png solved/image.png
python3 -m confluence.manual zebra --out written
python3 -m confluence.manual --out tokens
```

An indefinite or bare noun introduces a subject. A definite phrase
refers to exactly one earlier subject. Each subsequent sentence adds
one relation. Connect the scene across sentences. Sizes are small,
medium and large. Relations are left of, right of, above and below.
Colors are black, blue, brown, green, grey, orange, pink, purple, red,
white and yellow. The supported language is deliberately explicit.
Unknown modifiers, ambiguous references and contradictions raise errors.
The studio uses seed 1049. The generation command defaults to seed 23.
Use `--mode coupled` on the generation command to try the experimental
setting-dependent pose probabilities. The default keeps independent
pose choices with a common light adjustment. Both solve one field.

## What can I edit?

Select a subject, then drag it or set its coordinates. For a linked
region, choose that scope and click near a point on the active subject
before dragging. Shared pattern moves all points of one learned type.
Scene light changes the coarse measurements. Undo steps back and reset
returns to the preset. Re-solving can change nearby colors. There is no
depth ordering when subjects overlap. Download Geometry to keep the
observations, then load them with `--problem`.

The geometry file stores one array of ambient measurements in units of
1/256 of an RGB5 level. Each node contains position in scene pixels,
angle in degrees, width and height as percentages, and rows of local
x, y, linked region number, pattern index, three RGB5 levels and three
signed gains. You can change any of these numbers directly.

Direct token mode edits the quantized grid after inference and before
decoding. Click a cell and set its five integers. Only its 4 by 4
pixels can change. Use Tokens to save, then load with `--state`.
A subsequent geometry change replaces the grid. The decoder accepts
only 64 by 64 rows of RGB5, pattern index 0–255 and gain index 0–15.
The browser and Python both expand the same codebook once.

A generated subject can contain only a fragment or an unrelated
object. A consistent layout does not guarantee a realistic scene.
