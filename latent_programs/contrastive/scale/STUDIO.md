# Edit a generated scene offline

Run in the extracted folder or in the repository's `latent_programs/`.
Use Python 3.12. After setup you can generate and edit offline.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m contrastive.scale.studio 'horse' 'bridge' 'boat left of cat' 'boat right of cat' --seed 23 --out collection
python3 -m contrastive.scale.generate 'boat left of cat' --seed 23 --out drawing
python3 -m contrastive.generate 'boat left of cat' --seed 23 --out exclusion
python3 -m contrastive.studio 'horse' 'bridge' 'boat left of cat' 'boat right of cat' --seed 23 --out references
python3 -m contrastive.fixed 'boat left of cat' --seed 23 --out all-photos
python3 -m distinctive.generate 'boat left of cat' --seed 23 --out previous
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **collection/scenes.html** locally. Change the subject or relation
using the list of prompts. To make another collection, replace the
quoted prompts in the command above. Supply one known term, or two
joined by **left of**, **right of**, **above** or **below**. Use an
unsigned 32-bit seed.

In **collection/scenes.html**, **Gesture area** changes the initial outline
only where the ellipse estimated from the speaker’s pointing path covers
less than 6.25% of the photo. An asterisk in the Area column identifies
these observations. The refinement uses local color boundaries and the
location of the competing gesture. **Previous** uses the earlier outline.
**Exclusion** compares the two terms' appearance after dropping photos
that mention both terms when at least two examples remain. The counts
show retained and total references. A missing word gives weak evidence
that the object is absent.

**references/scenes.html** includes the alternative **All photos**, which
retains co-mentions. The two editors use identical photo triples. All
images are experimental. A silhouette can belong to the wrong thing.

## Try a manual edit

1. Select a subject. Group 1 is the background and group 2 is the first subject.
2. Click in the triangle or set A, B and C. Choose **Apply shape**. This
   replaces that subject's cell positions and corners with a mixture of
   its own three measured displacement fields. Materials, the parent
   transform and the other groups stay in place.
3. Use **Move region** to move linked cells. **One part** edits a single
   cell. **Parent group** moves the subject. **Shared type** changes the
   occurrences of one primitive. **Changed pixels only** shows their effect.
4. Save the coordinates with **Save JSON**. **Undo** reverses an action.
   Switching the rule or the prompt clears edits. **Open JSON** loads the
   saved cells. The source display and triangle belong to the preset only.

Use the same shape controls from Python. For the collection, fit 0 is Previous,
1 is Exclusion and 2 is Gesture area. Subject indices start at 1. The three weights
must be nonnegative and sum to one. The initial programs are unbent.

```bash
python3 -m contrastive.scale.shape 'boat left of cat' --seed 23 --subject 2 --mix 0.2 0.65 0.15 --fit 2 --out bent
python3 -m discovery.editor --state bent/state.json --png replay-bent.png
```

The replay commands accept a saved JSON file from the browser too.
Manual changes may put parts out of frame or in front of another subject.
The [study](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/contrastive)
includes all samples and failures.
