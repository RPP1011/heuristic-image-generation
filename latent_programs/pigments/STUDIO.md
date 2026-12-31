# Generate and edit a scene

Use Python 3.12 in the extracted folder or in `latent_programs/`.
Install dependencies once. All generation and editing can then run offline.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
```

For the local prompt editor run `python3 -m pigments.serve` and open
the printed address in a browser on that computer. Press Ctrl+C to
stop. Use **Supported words** to see all 80 nouns. A subject can have one
color. Connect two subjects with **left of**, **right of**, **above** or
**below**. Give a seed from 0 to 4294967295. Save edits before changing
the prompt. Requesting “orange orange” leaves the orange unchanged
because no independent examples of its color remain.

## Make a portable editor or one image

```bash
python3 -m pigments.studio 'a red boat left of a blue cat' 'a yellow bus' 'a green bridge' 'a purple tree above a pink apple' --seed 23 --out collection
python3 -m pigments.generate 'a red boat left of a blue cat' --seed 23 --out drawing
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **collection/scenes.html** in a browser. It contains the programs
you supplied. To build the whole set of 560 trials use
`python3 -m pigments.studio --all --out trials`. That file is about 65 MiB.

1. Group 1 is the background. Choose group 2 or 3 for a subject.
   Select a color, or click **original** to undo the prompt color.
   The default often tints almost every cell. Check **Include all cells**
   for uniform coverage. Applying a swatch resets that group's RGB
   values from its original colors. It leaves geometry in place.
2. Click in the triangle and choose **Apply shape**. It replaces the cell
   positions and corners with a weighted combination of three measured
   displacement fields. It preserves colors, parent transforms and
   sibling groups. Drag individual vertices with **Show handles**.
   **Move region** changes linked cells. **Undo** reverts one step.
3. **Changed pixels only** shows the extent of an edit. Use **Save JSON**
   to keep the actual program. **Open JSON** restores its cells. The
   palette and mesh triangle require their original preset. You can
   still change coordinates, groups and regions on imported programs.

## Edit a specific surface or bend and replay

```bash
python3 -m pigments.shape 'a red boat left of a blue cat' --seed 23 --subject 2 --mix 0.2 0.65 0.15 --out bent
python3 -m discovery.editor --state bent/state.json --png replay-bent.png
python3 -m pigments.select.generate 'a red boat left of a blue cat' --seed 23 --subject 1 --cell 14 --out targeted
python3 -m discovery.editor --state targeted/state.json --png replay-targeted.png
```

For the experimental selective rule use the part number from the
editor. Subject 1 corresponds to group 2. The reference color comes
from that cell in the original subject before any color words. Other
subjects with a color request use their dominant color as the
reference. This can preserve more markings but failed to distinguish
nearby competing gestures reliably.

## Compare three boundary estimates

```bash
python3 -m edges.studio 'horse' 'bridge' 'boat left of cat' 'boat right of cat' --seed 23 --out outlines
python3 -m edges.generate 'boat left of cat' --seed 23 --out edge
```

Open **outlines/scenes.html**. The experimental Edge version usually
expanded the object too far. The color generator uses Previous.
All images come from an experimental rendering system with frequent
errors in subject identity and boundaries. The bundle includes the
quantized programs and parameters, with no source photos or evaluation
annotations. Check its files with `sha256sum -c SHA256SUMS`.
