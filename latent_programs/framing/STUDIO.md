# Generate and edit scenes

After extracting the files, run these commands with Python 3.12 from the
extracted folder. With the full repository, start in `latent_programs/`.
Only installing the requirements needs network access.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m framing.studio 'boat above cat' 'boat below cat' --seed 23 --out pairs
python3 -m framing.generate 'boat above cat' --seed 23 --out drawing
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **pairs/scenes.html** in a current browser. The two scenes have
the same subjects and different placement. Each starts with the size
calculated from training gestures. Use **Earlier** to compare the previous
sizing rule. **Opposite** applies the scale change to the opposite
subject. The three buttons reset parent sizes and positions. Rotations
and local part edits stay in place. Use **Undo** to return to the last
setting. Arrows switch prompts and reset edits. Save JSON to preserve
your geometry or save the decoded PNG. The command line rendering is
in **drawing/image.png**.

For your own prompts, use one or more quoted pairs, with two terms
joined by a relation like *left of*, *right of*, *above* or *below*.
The seed must be an integer from 0 to 4294967295. Choose a different
output folder to avoid overwriting a previous page. The lightweight
archive includes the code and weights for fresh prompts. The full set
of 200 pair prompts requires the repository.

The [background editor](https://github.com/RPP1011/Heuristic-Learning/blob/knowledge-creation/latent_programs/backdrops/STUDIO.md) also accepts one term at
a time. It uses the previous pair sizes and allows you to try five
backgrounds. The following commands generate single subjects and pairs.

```bash
python3 -m framing.generate 'bridge' --seed 23 --out bridge
python3 -m backdrops.studio 'bridge' 'umbrella' 'boat above cat' --seed 23 --out settings
```

Both editors use the same renderer. The model often gets the objects
wrong and renders them floating in a blurry setting. It falls far short
of the requested quality. [All results and limitations](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/framing).
