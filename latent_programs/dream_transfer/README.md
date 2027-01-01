# Six examples, eight withheld prompts

[All eight outcomes](../run/dream_transfer/sample.jpg) · [Decoder comparison](../run/dream_transfer/control.png) · [Trial log](../run/dream_transfer/test/results.json) · [Protocol](PROTOCOL.md)

I fitted an optional prompt planner to six previously authored scenes from the [DreamLite2 sample](../dream_sample/README.md) and ran the remaining eight prompts once. It covers more subjects than the default browser planner on these prompts. The previous Python parser already covered the same four. The experiment gives no evidence of new subject acquisition.

| Planner | Rendered | Distinct layouts | Distinct 256px outputs |
| --- | ---: | ---: | ---: |
| Original browser | 1/8 | 1 | 1 |
| Original six-scene Python parser | 4/8 | 2 | 2 |
| Fitted controls only | 4/8 | 2 | 2 |
| Fitted controls and color | 4/8 | 2 | 4 |

An executable plan counts as a render even when it misses the request. Layout counts hash the scene after removing tones and grain. Output counts use decoded pixels. The browser's only render was a vase for a portrait with flowers.

## First run

| Number | Requested | What happened |
| --- | --- | --- |
| 01 | Portrait in a red leather jacket behind ribbed glass | The nearest part match treated “behind” as a noun and applied red to 46 head surfaces. It missed the garment and glass. |
| 02 | Oil painting of a curled cat on a windowsill | The cat and window are recognizable. The illustration misses the painting style. The new plan drops the stripes and opens the eyes. The previous parser kept them closed. |
| 03 | Castle, river and two planets | No scene. The fallback accepts one planet and has no castle. |
| 04 | Teal blouse and plain teal background | One background surface shifted toward teal. The sweater stayed yellow. |
| 05 | Three friends in a café | No scene. |
| 06 | Two red pandas on a branch | No scene. |
| 07 | Spoon | No scene. |
| 08 | Cinematic portrait surrounded by flowers | Same portrait as 01 and 04 before color edits. No flowers. |

## What was supplied and fitted

The input pairs, seed 2024, four drawing programs, the old parsers, pre-existing browser palette and WordNet 3.0 are supplied. No new geometry, scene grammar or subject-specific rules were added for this test. The drawing dispatch in the original sample is exposed as `draw_scene` for replay. All six original scenes match the saved JSON exactly. The eight test prompts were already in the paper and visible during development. They were excluded from fitting. This is a small exploratory comparison.

* The fitter tests individual words and word deletions on the **training** captions with the old parser to identify routing cues, defaults and optional slots. Named groups and text fields come from the actual scenes. This distills information from the authoring code. The six images alone would not supply it.
* Automatically switching existing controls generates 30 distinct configurations, including the six originals. The bank shares 3,908 surface records across 13,467 references. The bank occupies 1,908,742 bytes. The plan weights, index and derived WordNet vocabulary use 93,229 more bytes. Geometry is enumerated at one seed. The bank cannot infer unseen parts or positions.
* The JavaScript planner scores anchor matches and agreement with optional cues. It uses the browser planner when no example matches. Quoted strings can replace the value in a learned text slot. The generic lexical matcher uses short WordNet paths to link nearby nouns to existing group names. Its first-sense noun lookup can misread prepositions.
* Only the mug supplied usable native color responses. The fitter measured four varying surfaces across eight colors at the same seed and fitted least-squares maps for base tones. It leaves other tone coefficients intact. Color is an optional experiment. It changed 14,381 decoded pixels on 01 and 23,180 on 04. These counts measure change, not quality. The other two renders were identical to the control without color transfer.
* The portable planner is opt-in through `docs/generator/examples.mjs`. The site's default behavior is unchanged. Setting `material: false` as an option to `plan` disables lexical color transfer.

## Run locally

From `latent_programs`, use Node 24 and Python 3.12 with NumPy, SciPy, OpenCV and Pillow. To try a new prompt and replay the original token decoder, use a fresh output folder.

```sh
node dream_transfer/bin/plan.mjs /tmp/scene-trial "a steaming teacup"
python3 -m tabby.program /tmp/scene-trial/scene.json /tmp/scene-trial/decoded.png
node --test ../tests/examples.test.mjs
```

The downloadable archive has the original six training pairs in `training`, all four planners' results under `latent_programs/run/dream_transfer/test` and the fitted model in the adjacent `fit` directory. The trial log stores the folder used for repeated outputs within each prompt. No images enter the planner. The sheets in the archive are also provided at top level.

To reproduce from the archive, run from its `latent_programs` directory. The fitter needs the existing `cache/knowledge/wordnet.zip`. WordNet is distributed under [its license](../../docs/WORDNET-LICENSE.txt). The sheets require DejaVu Sans regular and bold. Use a fresh parent directory for each trial.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m dream_transfer.fit ../training /tmp/transfer-replay/fit
node dream_transfer/check.mjs ../training /tmp/transfer-replay/fit
python3 -B -m dream_transfer.trial /tmp/transfer-replay/fit /tmp/transfer-replay/test
python3 -B -m dream_transfer.report /tmp/transfer-replay
```

The test stores file hashes before evaluation and verifies them afterward. A refit can serialize equivalent WordNet dictionary entries in a different order. Compare parsed model data and decoded pixels across runs.
