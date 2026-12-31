# Explore scene detail

Use Python 3.12 in the extracted folder. In the repository, start in
`latent_programs/`. The archive includes the learned weights and code.
No training images, assessments or remote inference are required.

```bash
python3 -m pip install -r discovery/requirements.txt
python3 -m harmonics.studio --serve
```

Open http://127.0.0.1:8765/ on the same machine and enter a prompt.
Ctrl-C stops the local planner. To use an offline file without the server,
run `python3 -m harmonics.studio` and open `studio.html`. Custom presets
can be supplied as quoted prompts with `--seed 1049`.

## Try a prompt

```bash
python3 -m harmonics.generate --words
python3 -m harmonics.generate 'A red airplane above a blue airplane. A small white clock right of the red airplane.' --seed 1049 --out drawing
python3 -m harmonics.generate --state drawing/state.json --out replay
cmp drawing/image.png replay/image.png
python3 -m harmonics.generate --problem drawing/problem.json --out solved
cmp drawing/image.png solved/image.png
```

Introduce subjects with “a” or “an”, or a bare noun. Use “the” to point
back to exactly one earlier mention. Use one relation per sentence and
connect subjects across sentences. Sizes are small, medium and large.
Relations are left of, right of, above and below. Supported colors are
black, blue, brown, green, grey, orange, pink, purple, red, white and
yellow. The system rejects unknown modifiers and ambiguous references.
The generation command defaults to seed 23. The editor uses 1049.

Use the selector to compare all methods. The named CLI modes are
`--mode prior` for four averages, `detail` for signed contrasts,
`context` for the richer setting, and `linked` for coupled tokens.
The last is the default. Independent choices in context mode retained
slightly more fine contrast. Switching methods or prompts resets edits.

## Edit the representation

Select an occurrence and drag to reposition it. Choose Linked region or
One point and click near a point before dragging. Shared pattern moves
all occurrences of one observed motif. Scene light changes the coarse
measurements. These edits solve the field again, which can change nearby
colors. The solver cannot reason about visibility when subjects overlap.

Download Geometry and use `--problem` to solve it. Each node contains
x and y in scene pixels, angle in degrees, width and height in percent,
and points containing local x, local y, linked region, pattern, three
RGB5 values and three signed gains. Ambient measurements use units of
1/256 RGB5. For a manual example that bypasses text and chooses an
existing learned pose directly, run the following from the package.

```bash
python3 -m confluence.manual zebra --out written
python3 -m harmonics.generate --problem written/problem.json --out revised
python3 -m confluence.manual --out pure-tokens
python3 -m harmonics.generate --state pure-tokens/state.json --out direct
cmp pure-tokens/image.png direct/image.png
```

Direct token edits bypass spatial inference. Click an image cell, then
change the RGB5 levels, pattern index (0–255) or gain index (0–15).
Only that 4 by 4 cell can change. Download Tokens to preserve the
exact image and use `--state` to replay. New geometry replaces direct
edits. The decoder expands one 64 by 64 token grid. There is no layer
composition or image finishing pass.

These are experimental outputs. Shapes often contain missing pieces
or parts of another subject. The model does not understand general
prose, actions, perspective, support or occlusion.
