# Generate and edit the same scene under three subject fits

From the extracted generator directory or from `latent_programs/` in
the full repository, use Python 3.12. Only the package installation
needs network access.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m recurrence.studio 'horse' 'bridge' 'boat above cat' 'boat below cat' --seed 23 --out collection
python3 -m recurrence.generate 'boat above cat' --seed 23 --out drawing
python3 -m recurrence.fixed 'boat above cat' --seed 23 --out same
python3 -m layout.contact 'boat above cat' --seed 23 --out previous
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **collection/scenes.html** in a recent browser. Each prompt has
three sets of subject geometry. **Previous** uses the prior estimates.
**Structure alone** uses repeated local edge patterns when fitting
boundaries on the same source photos. **Structure and regrouping**
also changes which observations contribute to a pose. The programs
use the same renderer and background.

Choose a subject group and use **Parent group** to change its size,
angle or location. **Move region** moves all the cells with the same
region ID. **One part** adjusts a single cell. **Shared type** changes
all occurrences of a primitive. Use the changed-pixel view to inspect
which pixels a change affects. **Save JSON** keeps your geometry.
Switching fits or prompts resets the edits. **Open JSON** reloads your
saved scene. The PNG in **drawing/image.png** is the Python render.

The model supports one known term or a pair joined by a spatial
phrase such as *left of*, *right of*, *above* or *below*. Supply a seed
from 0 through 4294967295. Choose a new output folder for each run to
keep the earlier files. Related [pair layout](layout/STUDIO.md) and
[background](backdrops/STUDIO.md) editors are included. The generator
can draw misleading fragments, wrong objects and floating subjects.
[Results and limitations](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/recurrence).
