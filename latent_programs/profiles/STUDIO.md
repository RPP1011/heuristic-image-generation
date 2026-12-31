# Generate a scene and edit a region

Use Python 3.12 in the unpacked folder or the repository's
`latent_programs/`. After dependency installation everything runs offline.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m profiles.studio 'elephant' 'guitar' 'cup above pizza' 'cup below pizza' --seed 319 --out collection
python3 -m profiles.generate 'cup above pizza' --seed 319 --out drawing
python3 -m profiles.shape 'cup above pizza' --seed 319 --out outlines
python3 -m recurrence.generate 'cup above pizza' --seed 319 --out baseline
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **collection/scenes.html** in a recent browser. Pick a scene and
a **Starting fit**. The first uses the previous generator. The second
adjusts uncertain edges using the probability of a fourth observation
covering each cell. The third also estimates how to mix the three
observations coherently across detail scales. All use the same background
for each prompt.

Use **Move region** to drag a group of cells, or type an exact coordinate.
Switch **Original color** and **Shared detail** in either of the last two
fits to compare surfaces without changing your edit. Use **One part** for
a single cell or **Parent group** for a whole subject. **Shared type**
edits every use of one primitive. These edits disable material switching
because the materials can use different types.

**Undo** steps back once. Use **Save JSON** before switching trials or
starting fits, which reset edits. **Open JSON** restores a saved edit.
The Python renderer accepts the same file.

Prompts take one known term or two with a spatial relation and an
unsigned 32-bit seed. These generated images often contain fragments,
unrelated objects and inconsistent lighting. A region is a group of
cells inferred by the model and may divide or combine real parts.

[Methods, evidence and failures](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/profiles)
