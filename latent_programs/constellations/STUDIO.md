# Generate and move a region

Use Python 3.12 in the extracted directory or in `latent_programs/`
in the repository. After installing dependencies the model runs offline.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m constellations.studio 'giraffe' 'lamp' 'book left of bowl' 'book right of bowl' --seed 786 --out collection
python3 -m constellations.generate 'book left of bowl' --seed 786 --out drawing
python3 -m constellations.aligned 'book left of bowl' --seed 786 --out outlines
python3 -m recurrence.generate 'book left of bowl' --seed 786 --out baseline
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **collection/scenes.html** in a recent browser. Choose a scene and
a **Starting fit**. The first uses the earlier registration. The second
uses RGB matches across training photos to fit the pose and divide it into
editable regions. The third also uses those matches to estimate color
and detail. All use the same drawing commands and background for a prompt.

In either of the last two fits, choose **Move region**. Drag a handle
or enter a coordinate. Use **Original color** and **Shared edges**
to compare the two materials at your edited coordinates. **Undo** reverses
the last change. **One part** adjusts a single cell. **Parent group**
edits the subject. **Shared type** changes all instances of a primitive
and locks material switching because the materials can assign different
types. The change preview highlights affected pixels.

Choose **Save JSON** before switching trials or starting fits. Use
**Open JSON** to restore an edit. The Python renderer reads that file too.
Try one known word or a pair linked by a learned spatial phrase, with an
unsigned 32-bit seed. The model often confuses fragments and neighboring
objects. A region is an estimated group of cells. It may cut through
a real part or include several of them.

[Study, failures and frozen tests](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/constellations)
