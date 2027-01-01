# Fourteen DreamLite2 prompts in editable scene coordinates

The eight numbered folders are the remaining prompts from the [DreamLite2 paper, version 3](https://arxiv.org/pdf/2612.12225v3). I wrote their geometry, materials and lighting using the existing scene representation. The Python modules are authoring tools for individual illustrations. Neither prompt planner runs during construction or replay. The earlier six author-supplied examples are preserved in the download under `previous`. See `index.json` for the exact prompts, figures, zero-based positions in the 14-prompt pool and file paths.

The reference panels on the left come from the paper. I inspected the paper's examples while working. The compositions are manual interpretations, so this comparison measures what can be expressed with supplied geometry. It cannot establish automatic learning, generalization or a blind prompt score. The original eight-prompt planner results remain separate. No reference pixels, masks or crops enter scene compilation. The renderer resolves the whole scene in one visibility pass.

## Read the files

* `scene.json` is the complete editable structural latent, including local coordinates, material coefficients, depth and group transforms. The new scenes range from 17 to 1,130 surfaces. Sharing the drawing helpers does not compress those expanded JSON records.
* `edit.patch.json` edits one group. The original and edited token decodes are `decoded.png` and `edited.png`. Each patch changed visible pixels. No pixels changed outside the moved group's old or new footprint and declared shadow receivers, allowing for touched 4 × 4 blocks. The comparison uses the original fixed decoder. The earlier six folders have no new edit tests.
* `tokens.json` is the original 64 × 64 × 5 grid. Its decoder takes the grid and `run/book.npy` to produce 256 × 256 pixels.
* `field-1024.png` is a direct square render. `matched.png` is a direct render sampled at the dimensions of the PDF image object. The two narrow portraits use a centered viewport from a square sampled at the desired height. The earlier lake uses the existing JS renderer with a centered wide viewport, including a second 2048 × 512 version at the resolution explicitly stated in the caption. This framing loses some of the mountain tops and foreground. The full square is retained.
* `matched.tokens.json` and `matched.decoded.png` use a variable-size grid and the unchanged block codec and codebook. This is a separate resolution experiment. It needs more tokens than the fixed format. Each complete or partial 4 × 4 block gets a token. Only the final edges are extended when necessary, then output is restricted to the requested dimensions. A 1024 × 1024 output has 16 times as many cells as a 256 × 256 output. The input was our direct render rounded to 8-bit RGB. Replay uses no image. The two decoding paths agree exactly on every original 64 × 64 grid.
* `comparison.png` shows the PDF panel and matched token decode at 1:1. `comparison.jpg` and `direct.jpg` are reduced sheets showing the token and direct paths. `grid-report.json` measures differences between our two paths, independent of the reference.

## Assessment

The three friends, two pandas, two planets and separate clothing controls demonstrate arrangements the fitted planner could not produce on this set. The castle conveys the requested pixel-art style. The spoon has strong reflections, but the composition differs substantially from the paper's spoon. The figure and animal studies look illustrated. Facial anatomy, natural light, skin and fur are visibly behind the reference panels. Manual scenes also use new authored detail, so the comparison cannot isolate the planner as the only limitation.

The paper panels are from figures 1, 2a, 3 (DreamLite2 column), 8a (Ours), 11a (Reference) and 11b. Matching the dimensions of a figure in this PDF does not recover the unknown original generation resolution, compression level or any image area omitted by the publication.

## Replay from the complete archive

Run from the archive's `latent_programs` directory. Python 3.12, NumPy, Pillow, OpenCV and SciPy were used. No network or GPU is needed for replay.

```sh
python3 -m one_to_one.replay ../6/tokens.json ../pandas.png
python3 -m dream_manual.grids ../6/matched.tokens.json ../pandas-545.png
python3 -m tabby.program ../6/scene.json ../pandas-edit.png --patch ../6/edit.patch.json
python3 -m dream_manual.verify ..
```

Regenerate the eight manual scenes with `python3 -m dream_manual.studio /tmp/plates --proof`. For a quick draft of one scene, use `python3 -m dream_manual.studio /tmp/draft 7`. The complete source archive contains the original six scene files. To restore those examples and compare all 14 in a new folder, run the following after the eight-scene command. The optional lake viewport requires Node 24. The comparison sheets require PyMuPDF, DejaVu Sans fonts and the paper PDF.

```sh
python3 -m dream_manual.earlier ../previous /tmp/plates
python3 -m dream_manual.grids /tmp/plates
python3 -m dream_manual.compare /tmp/plates --paper /path/to/2612.12225v3.pdf
```

The compact JSON archive includes the scenes, both token formats, edit patches, records and manifests. The full archive adds replay code, the codebook, images and comparisons. Open Sans credits are in `latent_programs/tabby/fonts`.
