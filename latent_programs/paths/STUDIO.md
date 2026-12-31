# Compare the same prompt under three generators

Use Python 3.12. Run these commands in the extracted folder or in
the repository's `latent_programs/` folder. The first command
installs dependencies. Generation and editing work offline.

```bash
python3 -m pip install -r contours/requirements.txt
python3 -m backdrops.studio --words
python3 -m paths.studio 'a horse' 'bridge' 'boat left of cat' 'boat right of cat' --seed 23 --out collection
python3 -m paths.generate 'boat left of cat' --seed 23 --out drawing
python3 -m paths.local 'boat left of cat' --seed 23 --out same
python3 -m consensus.generate 'boat left of cat' --seed 23 --out earlier
python3 -m discovery.editor --state drawing/state.json --png replay.png
```

Open **collection/scenes.html** locally. Supply your own quoted terms in the
studio command to change the collection. Use any one of the 80 nouns
or two joined by left of, right of, above or below.

**Previous** reproduces the earlier regrouped generator. **No votes**
disables neighboring motif votes before storing each pose. **Path
match** also changes how the same three observations are aligned
and which leads the blend. The setting, seed and renderer are shared.
These are experiments. The path matcher failed the missing-region test.

- Inspect the silhouettes and the contribution table below the controls.
  Match measures two-way agreement between estimates. Only Path match
  uses it to choose the order. Low, Mid and Fine are mean mixing weights
  in the three bands. A, B and C follow the current observation order.
- Select group 2 or 3, then click in the triangle and choose **Apply
  shape**. This changes positions and corners according to fields
  measured in three observations. A, B and C follow the table order.
- Use **Move region** for linked cells, **Parent group** for the
  whole subject, or **Show handles** for a local corner edit. Use
  **Changed pixels only** to see the extent. Changing prompts or
  generators resets your edits. Save PNG or JSON first.
- **Open JSON** lets you continue editing an exported program.
  The observation table and triangle belong to the original preset.

## Bend a subject and change a color together

```bash
python3 -m paths.shape 'boat left of cat' --seed 23 --subject 2 --mix 0.2 0.65 0.15 --out bent
python3 -m discovery.editor --state bent/state.json --png replay-bent.png
python3 -m paths.paint 'a red boat left of a blue cat' --seed 23 --subject 2 --mix 0.2 0.65 0.15 --out targeted
python3 -m discovery.editor --state targeted/state.json --png replay-targeted.png
```

Use **--fit 0**, **--fit 1** or **--fit 2** with shape or paint in
the order above. The default for these two commands is 2. Subject 1
is the first noun, corresponding to group 2 in the editor. Weights
are nonnegative and sum to 1. Omitting the mixture from the paint
command changes only color.

The supplied color terms are black, blue, brown, green, grey, orange,
pink, purple, red, white and yellow. The estimated palette excludes
references mentioning the noun. “Orange orange” consequently has no
eligible color source and leaves the orange unchanged.

Use `sha256sum -c SHA256SUMS` to verify the extracted files. The
bundle contains the drawing programs, numerical parameters, match
scores and training observation identifiers. It contains no source RGB,
evaluation masks, gallery of outputs or recognition model.
