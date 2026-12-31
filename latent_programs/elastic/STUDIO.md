# Generate a scene, then set a shape by hand

Use Python 3.12 from this folder, or from the repository's
`latent_programs/`. After installing dependencies you can work offline.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m elastic.studio 'elephant' 'guitar' 'cup above pizza' 'cup below pizza' --seed 319 --out collection
python3 -m elastic.generate 'cup above pizza' --seed 319 --out drawing
python3 -m elastic.generate 'cup above pizza' --seed 319 --subject 2 --mix .2 .65 .15 --out custom
python3 -m elastic.fixed 'cup above pizza' --seed 319 --out fixed
python3 -m recurrence.generate 'cup above pizza' --seed 319 --out previous
python3 -m elastic.frame 'cup above pizza' --seed 319 --out framed
python3 -m elastic.contain 'cup above pizza' --seed 319 --out contained
python3 -m discovery.editor --state custom/state.json --png replay.png
```

Open **collection/scenes.html** in a recent browser. The prompt grammar
supports one known word or two joined by **left of**, **right of**,
**above** or **below**. Use an unsigned 32-bit seed.

1. Choose **Bend mesh**. Group 1 is the backdrop. Choose group 2 for
   the first subject, group 3 for the second. The command line counts
   subjects from 1, skipping the backdrop.
2. Click or drag in the triangle. Each vertex applies one displacement
   measured between the fitted pose and one of the three observations.
   Inside the triangle, the subject takes a weighted average of those
   three displacements. The labels A, B and C are local to this pose.
   The browser normalizes nonnegative inputs. CLI weights must sum to one.
3. Choose **Apply shape**. This replaces the selected subject's cell
   positions and corner offsets. The other subject, parent transforms,
   appearance values and region links stay fixed. Overlap can change
   what is visible. Use **Changed pixels only** to inspect the effect.
4. Use **Move region** to move linked cells together, **One part** to
   adjust one cell, **Parent group** to move a whole object or **Shared
   type** to edit all occurrences of a primitive. You can drag corners
   and type exact coordinates. Arbitrary edits can make gaps or overlap.
5. **Undo** restores the previous scene. Save JSON before switching
   scenes or fits. **Open JSON** or the Python command above replays
   the explicit geometry. Reopened JSON has the resulting coordinates
   and supports direct editing. The triangle belongs to the original
   prompt and seed, which also supply the three underlying fields.

**Fixed mesh** disables bending. **Previous** shows the earlier fit.
The separate `elastic.frame` command adjusts the two parent positions
after bending. Use `elastic.contain` to also shrink both parents when needed to fit in either direction. The primary study includes
its original clipped results. These experimental images often contain
unrelated objects, blurred edges or implausible materials. A region
can split or combine real parts.

[Methods and evidence](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/elastic)
