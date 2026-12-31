# Compare three choices of input for the same word

Use Python 3.12 in the extracted folder, or run from latent_programs
in the research repository. The first command installs dependencies.
Generation, replay and editing then work offline.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m patchvote.studio airplane tree 'boat left of cat' 'boat right of cat' --seed 1049 --out studio
python3 -m patchvote.generate 'boat left of cat' --seed 1049 --out drawing
python3 -m patchvote.paint 'a red boat left of a blue cat' --seed 1049 --mix 0.2 0.65 0.15 --subject 1 --out bent
python3 -m discovery.editor --state bent/state.json --png replay.png
```

Open **studio/scenes.html** locally. Select **Previous** for the earlier
competing word method, **Contour** for the boundary evidence experiment,
and **Memory** for the experiment using color, edges and texture in other
photos. All three run the same decoder. These are controlled comparisons
and remain below the image quality goal.

Use the selector to compare the outlines. The source table names
the three actual observation IDs behind each fitted pose. A sets the
coordinate frame. Before quantization, the outline weights are 62%,
22%, 16%. The first position has the most color weight too. Compare
the additional evidence with the base score. Similarity between
observations also affects grouping.

Select group 2 or 3 to edit a subject. **Move region** moves linked
cells. **Parent group** changes position, scale or rotation. Select
a point in the triangle and use **Apply shape** to warp a subject.
**Show handles** exposes the corners. Use **Save JSON** before
switching prompts. **Open JSON** imports an edited program. The
source table belongs to the preset.

The grammar accepts one of 80 words or a pair joined by left of, right
of, above or below. The paint command supports black, blue, brown,
green, grey, orange, pink, purple, red, white and yellow. The palette
excludes the named subject's own occurrences. Orange on an orange has
no independent evidence. Use --fit 0, 1 or 2 for the three choices.
The same seed and word choose the same pose index on a prompt reversal.

Run the following for the displaced-color comparison as well.

```bash
python3 -m integrity.studio airplane tree 'boat left of cat' 'boat right of cat' --seed 1049 --out controls
sha256sum -c SHA256SUMS
```

The bundle omits training and assessment photos, the memory search
and the evaluation masks. All source choices are encoded in the
quantized pose banks and editable shape data. No word or patch
search on the original photographs runs when drawing a new scene.
