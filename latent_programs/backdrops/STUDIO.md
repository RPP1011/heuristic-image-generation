# Generate an editable scene

Extract this folder. In a terminal in the extracted folder, use Python 3.12
and run the following commands. If using the repository, start inside
`latent_programs/`.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m backdrops.studio 'boat above cat' 'boat below cat' 'umbrella' 'bridge' --seed 23
```

Open **studio/scenes.html** in a current browser. Each prompt gets a
complete scene with the requested seed. Arrows switch scenes and reset
edits. Use **Move region** and drag a part of the subject, then change
the background. Undo restores the previous setting. To reshape one
part, use **One part**. To alter every occurrence of a motif, use
**Shared type**. Group 1 is the background and groups 2 and 3 are
the requested subjects in prompt order. Use **Save JSON** to keep your
current geometry. **Open JSON** imports it as its own scene.

Supply one term or two joined by a relation. Try `left of`, `right of`,
`above` or `below`. The model has 80 terms. It does not understand
long descriptions. Seeds range from 0 to 4294967295. A new call
overwrites `studio/scenes.html` unless you use `--out` with another
folder. The editor has no network dependency.

For just a PNG and its actual scene coordinates, generate and replay
with these commands.

```bash
python3 -m backdrops.guided 'boat above cat' --seed 23 --out drawing
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Swap `guided` for `mean` to omit sampled texture, `generate` to try
independent samples, `uniform` for uniform smoothing or `direct` for
8-bit projected color. The first four versions use the same 5-bit
readout. All of them use the same subject state for the same request.

This experimental model often draws fragments, unrelated objects and
implausible settings. Changing the background does little to correct
those problems. The [study and results](https://github.com/RPP1011/Heuristic-Learning/tree/knowledge-creation/latent_programs/backdrops)
describe the tests, training and limitations.
