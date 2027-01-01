# One subject vocabulary for text and RGB

The prompt planner and full-frame image encoder write the same small JSON latent. The planner can specify an instance directly. The image path estimates which subject is present, where it is, its size and whether to mirror it. Neither path needs a source image during replay. Both expand through [one dictionary](../../docs/vocabulary.json) and [one JavaScript compiler](../../docs/generator/vocabulary.mjs) into an ordinary [Tabby scene](../SCENE_FORMAT.md).

The [scene audit](SCENES.md) separates reusable geometry from detailed reconstruction. The default image code admits quantized geometry, shared catalog references and optional categorical roles. Use `--detail` to inspect the separate appearance fit. The text planner can now revise poses and try room prompts without a primary subject.

[Reverse source mapping](RESIDUALS.md) identifies unclaimed input regions. A separate experimental catalog learns repeated shapes from these regions and tests them on withheld pixels.

[Surface discovery](SURFACES.md) adds editable boundaries in those gaps. It reports the earlier measurements separately so local surface coverage stays distinct from object recognition.

[Structural selection and pixel tracing](SELECTION.md) use closed frames, attached pieces and renderer visibility. The [room rules](SELECTION.md#automatic-room-segmentation) recognize a narrow set of configurations. The current whole-image labels come from localized detections. [Independent person and chair searches](SELECTION.md#independent-chair-and-person-searches) use shape evidence. The [latest transfer study](GENERALIZATION.md) measures how much the new directional votes and geometry checks help, including failed chair and cat experiments. Most people still go undetected.

The [full inventory audit](COVERAGE.md) compares structural predictions and corrected scene geometry for 4,932 images. It tracks missed instances, false alarms, scene edits and the effect of rounding and overlap.

The [next pass](RECURRENCE.md) measures the effect of searching for face parts, bowl rims, raised seats and window panes. It includes a separate face review, a replay of missed heads and the remaining gaps across all 4,932 photos.

[Multiple subjects](MULTIPLE.md) traces image evidence into independent editable parts. It measures head placement in groups, demonstrates the two-cat case and distinguishes visual detection from text and selector matching.

The [background and object audit](GROUNDS.md) separates new sky and wall labels from sheep and sink detections. It shows how to move a fixture with its parts and reports sensitivity to blur and lighting.

The [person and part audit](ALIGNMENT.md) checks head positions across scales, traces a signed arithmetic error in the shoulder test and measures new control panels, toys and fruit.

[People in groups and ambiguous outlines](CONTEXT.md) checks for competing rotations, tests nearby figures and follows three previously empty scenes through the encoder and editable output.

[Testing unnamed outlines](OUTLINES.md) measures whether any candidate polygon could fit a missed region, including a separate review of 24 busy photos.

[People, appliances and aircraft](STANCE.md) measures the new rules against all 4,932 photos and tests whether moving a parent carries its parts along.

[Screens, cups, bicycles and pedestrians](ROAD.md) measures what happens when earlier detections supply training examples. It includes the effect of duplicate geometry on monitor visibility and a separate check of editable parts.

[Bowls, oranges and traffic lights](TRANSIT.md) checks which predictions pass both localization tests on the same object. It also covers monitor supports, independent part reviews and a failed vehicle experiment.

[People, birds, chairs and rackets](SILHOUETTES.md) separates recognition of a head from the fit of the body, checks the independent review and follows edits to the measured parts.

[Person outlines, giraffes, glasses and walls](STRIDE.md) checks body extent against an independent review, compares the larger-image search with the original and tests individual edits.

[Shoulders, beds, cars and tableware](FLANK.md) compares one-to-one matches, checks the placement of heads in 60 photos and shows which object parts move together.

[People in groups, books, chairs and floors](FELLOWS.md) tests when another person helps locate a missed head, separates neighboring books and checks visible floor patches.

[Water, boats, forks, bottles and cars](RELIEF.md) checks surface boundaries, isolated object matches and occlusion between a rider and a boat.

[Trains, keyboards, refrigerators and wave patterns](SWELL.md) tests new object families on previously unnamed photos, checks how parts move with their parents, and measures water detection under blur.

[Partial bodies and nested parts](HINGE.md) tests visible extent, competing outlines, freight doors, chair spindles, kitchen knives and groups of carrots.

[Standing figures and small objects](MARCH.md) checks upright silhouettes, head locations, suitcases, bottles and doughnuts in the same editable scene.

[Outdoor support, books and umbrellas](ROWS.md) measures foreground support separately from object detection and tests the effect of blurring the input.

[People in motion and round dishes](CLUSTER.md) reports automatic precision and recall across 4,932 photographs. It separates missed contours from rejected labels in the 26 lowest-coverage scenes.

[Small people in ordinary scenes](NEAR.md) measures how often a local search recovers a person, what survives integer replay and how much detection changes under reflection.

[Small cars and partially visible tables](OBJECTS.md) follows individual proposals through the scene checks, visible masks and editable JSON replay. It also identifies the remaining failures in the lowest-coverage photographs.

[Walls, floors and ceilings](PLANES.md) evaluates indoor outlines on 700 separate photos and traces how region construction, scene checks and existing geometry affect missed surfaces.

[Bed outlines and transfer](SPANS.md) separates the full score from new-photo performance, a four-fold refit and a same-box control. It includes an editable two-piece example.

[People from heads and shoulders](GAIT.md) measures the cost of missed heads, body height, width and lateral shift separately. It includes a cropped figure and an edit to the linked head and torso.

[Cars and their windows](MOTORCAR.md) compares the automatic search with the same outline placed in a known box and checks how well the new detections transfer.

[Umbrellas and facades](DOMES.md) separates canopy outlines from complete umbrellas, checks repeated windows against railings and reports the updated full audit.

[Glasses and place settings](TABLEWARE.md) measures how much the encoder misses during search, checks the effect of supplying locations and demonstrates an editable parent link.

[Iteration and missing subjects](ORCHARD.md) compares automatic feedback against an equal number of fixed searches. It tests rules for cars, umbrellas and sliced carrots.

[Label inventory and structural audit](HARBOR.md) documents 178 observed roles and how to trace each output back to its visual evidence.

[Chair recognition and context](COVE.md) checks whether remeasuring the whole object and combining evidence from other labels reduces false positives. It also tests cabinet doors, motorcycles and background sky. The [independent table probe](COVE.md#give-each-label-its-own-measurements) learns which pairs of measurements and which contour choices transfer across photos.

[Per-label decision trees and structural verification](REEF.md) tests 83 independent detectors built from 76 measurements. See the effect of reweighting frequent labels, the cost of accepting all proposals, and the silhouette checks for airplanes.

[Finding partial outlines and diagnosing perception](LAGOON.md) measures where the region search, label evidence and ranking lose objects. That audit covers aircraft formations, close-up cabin details and dishes behind food.

[Learning where edges belong](SOUNDINGS.md) compares two detectors for each of 41 labels, with decision paths and a spatial control. The default encoder also checks for overlapping surface patterns, converging umbrella seams, competing head interpretations and duplicate panes.

[Learning per-label rules](LABEL_RULES.md) tests independent detectors made from shared measurements, candidate ranking and transferable spatial relationships. This experiment runs separately from the default encoder.

[Screens, books and visible people](CROSSING.md) reports a second measurement of unnamed screen candidates in live photographs.

[People, bowls and kitchen surfaces](COURT.md) describes the previous audit. The [display grammar](CHILD_GRAMMAR.md) tests whether a device outline predicts the position of its screen.

[Image feedback](AVENUE.md) reports the previous structural audit and compares the default searches with iterative detection and segmentation. The [boundary grammar](GRAMMAR_SEGMENTS.md) adapts the program intersection approach in Cawl Inferior. Try both with `python3 -B -m shared_vocab.iterate photograph.jpg results --grammar voted`.

[People in groups, striped umbrellas, bottles and room surfaces](SQUARE.md) traces missed people through the local gradient detector and its context rules.

[Cups, suspended lights and toy figures](PLAZA.md) covers earlier detection, placement and rounding checks.

[Standing groups, sports balls, spoons and room details](COMMONS.md) reports the earlier visibility, multiple people and training overlap checks.

[Chair backs, filled bowls and stop signs](MARKET.md) checks when layer order hides a correct outline.

[People, fruit, playing surfaces and lights](FORUM.md) reports the previous audit, the gap between missing labels and inaccurate geometry, and the effects of individual edits.

[People, canopies, bowls and signals](ARCADE.md) checks what survives saving and editing the scene.

[Kites and aircraft formations](FLIGHT.md) tests whether wings move with the selected aircraft and explains why the new chair and bottle rules were withheld.

[Finding distant people](CENSUS.md) compares a full-body search with reflected head measurements, tests independent edits and audits the group references.

[Finding displays in cluttered scenes](ANCHORS.md) tracks device recognition separately inside and outside the fitting pool and tests independent edits to neighboring screens.

[Small figures, rows and crowd masks](GATHER.md) reports object precision and recall, separates group and individual masks, and measures what changes after quantizing the geometry.

[Small figures, analog clocks, laptops and bottles](UPRIGHT.md) separates the effect of a second measurement scale from the new object rules. It checks clock hands, head positions and the effects of edits.

## Try it

Run from `latent_programs/` with Node 20 or later and Python 3.12 with NumPy, SciPy, Pillow and OpenCV with SIFT. Each destination should be empty.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m shared_vocab list
python3 -B -m shared_vocab plan "two red pandas on a tree branch" /tmp/plan
python3 -B -m shared_vocab plan "an office" /tmp/office --seed 2
python3 -B -m shared_vocab encode /path/to/photo.jpg /tmp/seen --evidence
python3 -B -m shared_vocab names /tmp/seen/latent.json
python3 -B -m shared_vocab parts /tmp/seen/latent.json /path/to/photo.jpg /tmp/surfaces --budget 128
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

The shipped dictionary occupies 1,796,510 bytes or 488,016 bytes with gzip. Affine normalization stores 2,565 distinct outlines for 3,764 surface uses. Only 43 outlines recur across different subject IDs. The rest still cost storage. The 18,318-byte sketch bank is included in the dictionary. It is a different mechanism from the filled shapes. The token book takes 16,512 bytes. The historical 866,711-byte classifier is excluded from the inference bundle. The disposable 80-pixel lookup cache occupies 604,839 bytes. Expanded scenes and per-image output files take additional space if saved.

The photo programs are supervised single-view examples. Their regions frequently have no anatomical meaning. Matching a named variant does not establish part discovery, novel poses, accurate counts or photorealism. Review [photo terms and records](../vocab_photos/SOURCES.md) before any public release. Some indexed licenses carry noncommercial, share-alike or no-derivatives restrictions.

## How the image path decides

1. Fit the full frame into a 256-unit square and estimate background color from its border. Exact padding from the old dataset exporter is removed. The path receives RGB only.
2. With a nearly uniform border, compare both orientations of each foreground region against all 189 variants and seven head views. Also test the complete region to keep disconnected objects together. A soft silhouette overlap is penalized for color mismatch and for matching a textured object to a flat symbol.
3. In clutter, scan 104 variants or parts with sufficient photometric detail at multiple scales. Use masked intensity correlation and RGB errors. A displaced child may support another occurrence only with a consistent local whole-object match and an already accepted instance. Infer the parent position from the child offset. Overlapping hypotheses compete.
4. When the scan leaves a photographic input without a match, compare up to three [regions](../vocab_evidence/saliency.py) with catalog silhouettes. Require soft Dice of at least 0.955 and mean color error of at most 0.09. A local rendering check can still withhold the placement. No global score can lower the threshold.
5. The structural path measures panels, horizontal divisions and repeated edges. On a photo without an accepted catalog instance, [room rules](room_rules.py) can replace that layout with a set of bounded polygons. Material gates propose candidates. Geometry and contact decide the labels. The separate detailed path fits appearance and skips room rules.
6. [Whole-image evidence](../vocab_evidence/README.md) is computed last. In `decisions.json`, each label points to source measurements. The score is the fraction of visible content inside their union. It includes children, and can include background inside a catalog box. Parent and child scores overlap. Unverified proposals are skipped. The encoder may return no labels. Use `--evidence` to include the same report on plain inputs.

## Evidence and reproduction

The following records describe the earlier subject matcher before the placement check and scene fitting. See [scene experiments](SCENES.md) and the [current RGB rule study](../run/shared_vocab/44138_rules.json) for subsequent behavior. Preserve those original records when running new checks.

* [Catalog replay and small audit](../run/shared_vocab/check.json). All 189 neutral 80-pixel renders recovered their subject and variant from RGB alone. This is a self-consistency test. The 18 separate audit frames were inspected while designing the matcher. Five received the target label (three airplanes and two pizzas), and 13 received no label. The old forced six-way classifier got 14 of 18. Use the legacy study for its original specialized task.
* [Photo tagger](../run/vocab_evidence/evaluation.json). On 306 held-out COCO frames with at least one eligible tag, the first suggestion matched a tag in 55 and the first five in 128. Popularity alone got 22 and 84. A further 52 frames had no eligible tag. The [protocol](../vocab_evidence/PROTOCOL.md) describes the split. No template source ID entered the test set.
* [Region and tag agreement alone](../run/shared_vocab/regions.json) proposed a subject on 56 of the 306 eligible frames. 23 had an eligible matching tag. These tests give credit for any eligible annotated subject, including a secondary object. They do not measure box or pose accuracy.
* [End-to-end decisions](../run/shared_vocab/photos.json) include all 358 test frames, the matching method and all emitted instances. On the 306 eligible frames, 23 matched a label, 35 returned an unmatched subject and 248 abstained. This gives 39.7% matching labels among nonempty predictions and 7.5% overall. Three of 52 unscorable frames had predictions. All 23 matches used the tag and region test. This split supplies no evidence that the intensity scan itself transferred. The score does not verify the instance location, count, appearance or pose.

Manual checks found plausible zebra direction on 17873, an incorrectly mirrored microwave on 20268, one of two sheep on 27438, and an orange inferred from apples on 10478. In the archived audit, frames 32513 and 59868 received a false red panda head label because a uniform border enclosed the photograph. The [current border check](HINGE.md#photograph-borders-and-the-full-observer) recovers the oven in 59868 and leaves 32513 unnamed. This encoder is not a reliable source of automatic supervision for new categories.

Use the following commands in a full checkout. The last three need the existing COCO cache. No download or GPU job is required.

```sh
python3 -B -m shared_vocab.catalog
node --test ../tests/*.test.mjs vocab_posters/check.test.mjs
python3 -B -m unittest shared_vocab.test_shared shared_vocab.test_rules vocab_struct.test_build vocab_photos.test_subjects vocab_sketch.test_bank vocab_evidence.test_rank stripes.test_primitive
python3 -B -m shared_vocab.check /tmp/current-check.json --audit
python3 -B -m shared_vocab.transfer /tmp/current-regions.json
python3 -B -m shared_vocab.photos /tmp/current-photos.json --workers 4
```

To extend the catalog, add a named entry with `aliases`, `source` and an isolated `scene` to a source collection in [catalog.py](catalog.py). Rebuild the catalog. The browser lexicon and the Python prototype index then include it automatically. The label can appear in whole-image results as soon as an occurrence passes the local checks. Keep the exact catalog with saved latents. Version mismatches fail explicitly.
