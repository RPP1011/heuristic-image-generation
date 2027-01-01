# One subject vocabulary for text and RGB

The prompt planner and full-frame image encoder write the same small JSON latent. The planner can specify an instance directly. The image path estimates which subject is present, where it is, its size and whether to mirror it. Neither path needs a source image during replay. Both expand through [one dictionary](../../docs/vocabulary.json) and [one JavaScript compiler](../../docs/generator/vocabulary.mjs) into an ordinary [Tabby scene](../SCENE_FORMAT.md).

The [scene audit](SCENES.md) separates reusable geometry from detailed reconstruction. The default image code admits quantized geometry, shared catalog references and optional categorical roles. Use `--detail` to inspect the separate appearance fit. The text planner can now revise poses and try room prompts without a primary subject.

[Reverse source mapping](RESIDUALS.md) identifies unclaimed input regions. A separate experimental catalog learns repeated shapes from these regions and tests them on withheld pixels.

## Try it

Run from `latent_programs/` with Node 20 or later and Python 3.12 with NumPy, SciPy, Pillow and OpenCV with SIFT. Each destination should be empty.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m shared_vocab list
python3 -B -m shared_vocab plan "two red pandas on a tree branch" /tmp/plan
python3 -B -m shared_vocab plan "an office" /tmp/office --seed 2
python3 -B -m shared_vocab encode /path/to/photo.jpg /tmp/seen --evidence
python3 -B -m shared_vocab names /tmp/seen/latent.json
python3 -B -m shared_vocab locate /tmp/seen/latent.json --photo /path/to/photo.jpg --overlay /tmp/evidence.png
python3 -B -m shared_vocab encode /path/to/photo.jpg /tmp/detail --detail
python3 -B -m shared_vocab render /tmp/seen/latent.json /tmp/replay
```

In the local web app use **Subjects: two red pandas on a tree branch** or **Sketch: a dog and a bicycle**. The editor has a **Subject latent** option. A saved image-encoder latent can also be pasted into the scene field. The browser handles planning, editing, expansion and rendering. Image inference runs in Python. Complete poster prompts still use the existing setting builders.

`semantic_fit.encode` now calls the shared encoder by default in this checkout. `--legacy` and an explicit `--model` retain the six-class experiment. Its original Python inference functions, fitted weights, evaluation and standalone release are unchanged.

Every run writes a compact `latent.json`, an index of names in `entities.json`, expanded `scene.json`, unquantized `direct.png`, integer `tokens.json` and final `decoded.png`. The trace is in `plan.json` or `decisions.json`. Only the latter contains match scores. On uncertain input the encoder can emit an empty instance array and a flat background. Inspect the decision before using any result as supervision.

An image encoding also writes `source.json`. It links each entity ID, name and alias to the input measurement and the corresponding latent field. Use [the source mapping guide](SCENES.md#trace-a-name-to-the-photograph) to look up a label, assign a role or move a named panel. The decoder works with the latent alone and the shared vocabulary.

## Make an edit without either encoder

Save this example as `manual.json`, then run `python3 -m shared_vocab render manual.json /tmp/manual`.

```json
{
  "vocabulary": "20dab11d4985b375",
  "background": [245, 243, 234],
  "instances": [
    {"concept": "red_panda", "position": [64, 128], "size": 100, "mirror": true},
    {"concept": "red_panda", "position": [192, 128], "size": 100,
     "joints": {"right_head": {"turn_deg": 12}}}
  ]
}
```

Change the second head angle and the first animal stays fixed. A root transform moves all attached descendants. The `right_head` name refers to the source guide's right animal even if the occurrence is now on the left. To request the isolated child, set `"part": "right_head"` on a red panda instance. The group names are available under each variant's `parts` in the dictionary.

* Positions and longest spans use 256-unit scene coordinates. Group shifts use local units. Angles are in degrees. Optional fields are `variant`, `color` (RGB tint), `mirror`, `turn_deg`, `joints`, `part` and a reference to a named pattern. A sketch can use two signed integer `pose` coefficients from −127 to 127.
* The text path matches the longest known phrases, counts, colors and simple spatial relations. The support rule samples top and bottom silhouettes, then adjusts vertical placement before shading. It uses a contact heuristic and can fail on unusual shapes. Unresolved words survive in the plan. A shared stripes definition can bind to unrelated objects, for example “a striped elephant and a striped bicycle”.
* Names and materials are scoped to each occurrence. The expander emits geometry into one depth-ordered scene. Visibility is resolved before shading. The 64 × 64 × 5 token grid is a subsequent lossy representation. Neither scene compilation nor the token decoder pastes RGB cutouts.

## Coverage and costs

There are **156 canonical subjects** with 189 variants. 105 have a non-sketch option and 51 are sketch-only. Thirty-three names have two variants. A separate browser test verifies visible matches for 69 of 80 COCO category names, including specialized interpretations such as a sailboat for boat and the portrait for person.

| Variant | Entries | What supplied the structure |
| --- | ---: | --- |
| [Structural](../vocab_struct/README.md) | 26 | 12 COCO studies, two guided DreamLite2 reconstructions, a manually drawn portrait and 11 existing illustrations |
| [Photo](../vocab_photos/README.md) | 47 | COCO category names and polygons from 46 photos, then fitted color regions and shading |
| [Poster](../vocab_posters/README.md) | 32 | Isolated subtrees of the existing generator |
| [Sketch](../vocab_sketch/README.md) | 84 | Quick, Draw! pose records, including 20 additions sharing the same 29 curves |

The shipped dictionary occupies 1,796,510 bytes or 488,016 bytes with gzip. Affine normalization stores 2,565 distinct outlines for 3,764 surface uses. Only 43 outlines recur across different subject IDs. The rest still cost storage. The 18,318-byte sketch bank is included in the dictionary. It is a different mechanism from the filled shapes. Extra inference weights take 866,711 bytes for the photo ranker and 16,512 bytes for the token book. The disposable 80-pixel lookup cache occupies 604,839 bytes. Expanded scenes and per-image output files take additional space if saved.

The photo programs are supervised single-view examples. Their regions frequently have no anatomical meaning. Matching a named variant does not establish part discovery, novel poses, accurate counts or photorealism. Review [photo terms and records](../vocab_photos/SOURCES.md) before any public release. Some indexed licenses carry noncommercial, share-alike or no-derivatives restrictions.

## How the image path decides

1. Fit the full frame into a 256-unit square and estimate background color from its border. Exact padding from the old dataset exporter is removed. The path receives RGB only.
2. With a nearly uniform border, compare both orientations of each foreground region against all 189 variants and seven head views. Also test the complete region to keep disconnected objects together. A soft silhouette overlap is penalized for color mismatch and for matching a textured object to a flat symbol.
3. In clutter, scan 104 variants or parts with sufficient photometric detail at multiple scales. Use masked intensity correlation and RGB errors. A displaced child may support another occurrence only with a consistent local whole-object match and an already accepted instance. Infer the parent position from the child offset. Overlapping hypotheses compete.
4. The [photo ranker](../vocab_evidence/README.md) supplies independent evidence for just 57 labels. For uncertain frames, compare silhouettes from up to three RGB-derived [regions](../vocab_evidence/saliency.py) against the full catalog. A first-ranked tag scoring at least 1.0 can support one region with soft Dice of at least 0.72. Other entries require at least 0.955 and a mean color error of at most 0.09. These are heuristics, not calibrated probabilities. Scores and placement evidence are recorded. The optional `--evidence` switch also requests rankings on plain backgrounds.
5. The dictionary supplies appearance and internal pose. A photometric check can withhold unverified tag placements. The structural path measures panel boxes, a candidate horizontal division and runs of repeated edges. None has a semantic class. The separate detailed path fits shaded regions. Neither estimates individual joint rotations or text. A successful tag can be localized to the wrong region.

## Evidence and reproduction

The following records describe the earlier subject matcher before the placement check and scene fitting. See the [new comparison](SCENES.md) for current behavior. Preserve those original records when running new checks.

* [Catalog replay and small audit](../run/shared_vocab/check.json). All 189 neutral 80-pixel renders recovered their subject and variant from RGB alone. This is a self-consistency test. The 18 separate audit frames were inspected while designing the matcher. Five received the target label (three airplanes and two pizzas), and 13 received no label. The old forced six-way classifier got 14 of 18. Use the legacy study for its original specialized task.
* [Photo tagger](../run/vocab_evidence/evaluation.json). On 306 held-out COCO frames with at least one eligible tag, the first suggestion matched a tag in 55 and the first five in 128. Popularity alone got 22 and 84. A further 52 frames had no eligible tag. The [protocol](../vocab_evidence/PROTOCOL.md) describes the split. No template source ID entered the test set.
* [Region and tag agreement alone](../run/shared_vocab/regions.json) proposed a subject on 56 of the 306 eligible frames. 23 had an eligible matching tag. These tests give credit for any eligible annotated subject, including a secondary object. They do not measure box or pose accuracy.
* [End-to-end decisions](../run/shared_vocab/photos.json) include all 358 test frames, the matching method and all emitted instances. On the 306 eligible frames, 23 matched a label, 35 returned an unmatched subject and 248 abstained. This gives 39.7% matching labels among nonempty predictions and 7.5% overall. Three of 52 unscorable frames had predictions. All 23 matches used the tag and region test. This split supplies no evidence that the intensity scan itself transferred. The score does not verify the instance location, count, appearance or pose.

Manual checks found plausible zebra direction on 17873, an incorrectly mirrored microwave on 20268, one of two sheep on 27438, and an orange inferred from apples on 10478. Frames 32513 and 59868 show another failure. A border around the photograph makes the interior appear to be a single object and the encoder selects a red panda head in a kitchen. These errors are retained. This encoder is not a reliable source of automatic supervision for new categories.

Use the following commands in a full checkout. The last three need the existing COCO cache. No download or GPU job is required.

```sh
python3 -B -m shared_vocab.catalog
node --test ../tests/*.test.mjs vocab_posters/check.test.mjs
python3 -B -m unittest shared_vocab.test_shared vocab_struct.test_build vocab_photos.test_subjects vocab_sketch.test_bank vocab_evidence.test_rank stripes.test_primitive
python3 -B -m shared_vocab.check /tmp/current-check.json --audit
python3 -B -m shared_vocab.transfer run/shared_vocab/regions.json
python3 -B -m shared_vocab.photos /tmp/current-photos.json --workers 4
```

To extend the catalog, add a named entry with `aliases`, `source` and an isolated `scene` to a source collection in [catalog.py](catalog.py). Rebuild the catalog. The browser lexicon and the Python prototype index then include it automatically. A new label needs independent training examples to participate in the optional statistical tagger. Keep the exact catalog with saved latents. Version mismatches fail explicitly.
