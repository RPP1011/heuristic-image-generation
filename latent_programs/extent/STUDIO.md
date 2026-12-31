# Draw from words or write the geometry

From the extracted generator directory or the repository's
`latent_programs/` directory, use Python 3.12 with the packaged
requirements. The model runs offline after installation.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m extent.studio 'giraffe' 'lamp' 'book left of bowl' 'book right of bowl' --seed 786 --out collection
python3 -m extent.generate 'book left of bowl' --seed 786 --out drawing
python3 -m extent.shape 'book left of bowl' --seed 786 --out outlines
python3 -m recurrence.generate 'book left of bowl' --seed 786 --out baseline
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **collection/scenes.html** locally. Select a trial and switch
**Starting fit**. The first change constrains object size from gesture
statistics during fitting. The second keeps geometry fixed while
using derivatives to re-estimate surface appearance. The background
stays the same. All three use the same drawing commands.

Select **Move region** and drag a handle, or enter a numerical coordinate.
For the last two fits, click **Original color** or **Integrated edges**
to apply a different material without moving the edited geometry. **Undo**
reverses a material change. Shared type edits lock that switch because
the two materials use different primitive types.

**One part** changes a cell, **Parent group** transforms the subject,
and **Shared type** changes every occurrence of a primitive. Use the
changed-pixel preview to see which pixels move. **Save JSON** before
switching fits or trials to preserve an edit. Use **Open JSON** to
replay it. The Python decoder accepts the same file.

One known word or two linked by a spatial phrase and an unsigned
32-bit seed are supported. Images can show a different object or
fragment, conflicting edges and poor background integration.
[Complete evaluation and source code](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/extent).
