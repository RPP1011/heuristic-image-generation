# Testing head position and part attachment

The [fifth audit](../run/shared_vocab/alignment.json) measures automatic inference on the same 4,932 development photographs as the [previous audit](GROUNDS.md). The encoder now labels 70 more frames. Of those, 40 have a one-to-one box match and 34 have a visible mask match. An isolated label can be wrong or describe a small part of a much larger scene.

| Structural measure | Previous | Current |
| --- | ---: | ---: |
| Frames with no visible name | 3,132 | 3,062 |
| Frames with a COCO object proposal | 833 | 919 |
| COCO object proposals | 1,003 | 1,142 |
| Box hits out of 33,078 | 522 | 605 |
| Mask hits out of 33,078 | 459 | 524 |
| Frames with a box hit | 464 | 524 |
| Frames with all non-crowd boxes matched | 31 | 32 |
| Original 35 without any visible name | 6 | 3 |
| Box hits among their 240 instances | 24 | 27 |
| Mask hits among those instances | 20 | 23 |
| Additional reviewed regions matched out of 441 | 20 | 21 |

Counting follows the [inventory protocol](COVERAGE.md). Same-class assignments maximize the number of matches at intersection over union of 0.50, separately for boxes and masks. The round trip through the quantized latent retains 605 box and 522 mask hits. There are 537 proposals without a box match. A proposal can be a false alarm, poorly localized or missing from the evaluation annotations. All 331 crowd groups remain unresolved. There is some overlap for 21 groups. Only 96737 exceeds half and the large figure there is spurious. No scene has a complete audit of its contents.

## Finding the failure in the person rule

[Shoulder verification](shape_checks.py) compares changes across a contour with changes on either side. The profile path took differences of unsigned 8-bit samples. A small drop of three levels could become an increase of 253. Sampling in floating point fixes both orientations. [Tests](test_shape_checks.py) compare a small step in each direction and equivalent integer and float inputs.

The fix alone lost six earlier boxes, including partially obscured people. The [revised test](profile_shape.py) allows one strongly supported side while checking shoulder direction and whether the legs are visible or the frame is cropped. For marginal peaks at least 12.75 pixels wide, it checks the same head at 0.83, 1 and 1.2 times the candidate width. It compares local edge directions and relative contrast around the strongest alignment. The resulting agreement can confirm the original pose. Moving the peak to the strongest nearby response could switch identity in a group, so the emitted center stays fixed. These choices are programmed. The directional weights and comparison votes come from the earlier [head study](MULTIPLE.md).

| Change from previous audit | Extra proposals | Boxes gained | Boxes lost | Masks gained | Masks lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signed arithmetic alone | 46 | 32 | 6 | 22 | 5 |
| Signed arithmetic, flank and scale checks | 127 | 76 | 0 | 60 | 1 |
| Including toys and fruit | 139 | 83 | 0 | 66 | 1 |

In 94774 the additional outlines occlude an earlier body. Mask 1293058 drops below threshold while 1746778 now matches. Sorting profile families by vertical head position recovers the first mask but loses another. Testing six orderings across 25 photos with multiple profiles changed mask assignments in only two photos. The current implementation preserves the existing draw order. In the group portrait it still extends legs through the table.

## Independent review of head centers

Three agents each saw 45 shuffled, unmarked full frames with coordinate rulers. The [estimates](../run/shared_vocab/angle_review.json) are center x, center y and width in the unpadded frame with a longest side of 160 pixels. Profiles, back views and partially visible people count. Widths below four pixels and uncertain specks were excluded. Reflections, photographic figures and distant people are ambiguous. We selected the 120 changed profile photos and 15 random controls. Each photo was seen by one reviewer. This sample measures a change on selected cases and cannot estimate population recall.

The [comparison](audit_profiles.py) requires a center within 35% of the estimated width and a predicted width from 60% to 150% of that estimate. Each head can match once. Of 325 marked heads, 46 of 59 earlier detections and 137 of 186 current detections matched. The count of photos with multiple matched centers rose from 9 to 28 out of 64 marked as containing several people. The earlier independent sample of 180 photos rose from 185 to 195 matches among 424 marks. The two samples can overlap.

To locate errors, [replay](probe_profiles.py) checks each missed center against the profile search at successive stages. A second run starts from the review centers and widths together in each photo. It calls the same body fitter, with the normal stance test, and scores the resulting person families against the non-crowd annotations. This removes head selection and other scene geometry. It can reveal multiple problems at once. A matching body alone does not establish head identity.

| First stage without a nearby match | Missed head marks | Box hits after supplying centers | Mask hits after supplying centers |
| --- | ---: | ---: | ---: |
| No distinct peak even at raw score 3 | 83 | 41 | 29 |
| Edge and relative comparison cutoffs | 87 | 53 | 37 |
| Body or scale checks | 17 | 8 | 6 |
| Later competition or reassignment | 1 | 1 | 1 |
| Total | 188 | 103 | 73 |

The 73 mask hits belong only to a diagnostic using supplied positions. None enter the automatic results. In a [separate control](../run/shared_vocab/head_controls.json) on 63648, the child's nearby peak fails the score check. Supplying (21, 20) with width 30 returns a box at IoU 0.66 but misses the mask. The pose also fails the standing test. The two other empty original frames contain cats. [Replaying their marked centers](probe_feline.py) still fails ear verification in 11398. The ears pass in 29643 but the refined face score is only 1.50.

### Failed controls

* Clock digits in 15073, circular objects and a toy bear produced false people. Testing 90, 180 and 270 degree rotations at 313 profile heads exposed some ambiguous shapes. Rejecting the ten strongest rotated responses would remove one matched box and one matched mask. This remains a diagnostic.
* A separate exploratory ranking used 10 channels of local gradients and contrast. We added 42 estimated heads across 76 more development frames to the earlier fitting notes. Among the top 150 eligible peaks outside those notes and away from previously detected heads, the original ranking placed 106 centers inside a person mask. Adding a quarter standard deviation of a boosted score gave 113. Extra trees at the same weight gave 106. An interior point can fall on any body part. This weak proxy and the extra fitting cost did not justify using either model. No instance annotations trained these scores.

## Three previously empty photos

* **1573** contains a [control panel](cookware_shape.py) with four repeated knobs. The search predicts the outer pair from the inner spacing and checks for panel edges above and below. The strip overlaps the supplemental outline at 0.58. Its oven parent is absent, so the strict audit records a parent mismatch. Two further strips appear in 94132 and 101132, with six and five knobs. In 94132 the strip is on a toy. Blur at sigma 0.65 loses this strip and introduces a clock tower.
* **47178** contains nine annotated teddy bears. The [toy rule](plush_shape.py) uses paired dark marks, optional nose geometry and round ear arcs. It recovers one inverted bear at mask IoU 0.55. The head passes the supplemental check. Both eyes and both ears overlap their targets, but their immediate parent is the head and the review expects the bear. We keep these four strict mismatches. The three detections across all 247 bears pass box and mask checks. The torso uses proportions with local edge adjustments and overlaps a baby in 80016. Blur at sigma 0.7 adds three false alarms.
* **57138** contains a [fan of bananas](fruit_shape.py). Three elongated lobes establish the fan and support two neighbors. Two masks pass at 0.61 and 0.68. The three individual lobes miss a joint annotation. A second branch follows isolated crescents. In 101686 two visible fruit have no banana references. Across 401 annotated bananas, nine proposals achieve four box and three mask matches. Blur at sigma 0.65 loses the fan and its neighbors and adds a plate rim.

Horizontal reflection retained all three strips, three bears and nine fruit in the photo inventory. These are narrow rules with strong sensitivity to pose and detail. Every rule consumes the same luminance frame. No filename, reference mask, review mark or category annotation is available to the detectors.

## Test the editable representation

In the automatically encoded 47178 latent, moving the head by (8, −12) carries the ears and eyes while preserving the body. Moving the panel in 1573 carries all four knobs. Moving one banana in 57138 preserves the other four. The following hand-written control tests the same nested edit without a photograph. Compare group transforms after expansion. Only the first piece should stay fixed.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "teddy_bear", "form": "hide", "outline": [56,104,184,104,196,224,52,224]},
    {"role": "bear_head", "form": "clay", "parent": 0,
     "outline": [68,48,180,48,176,128,72,128]},
    {"role": "ear", "form": "bark", "parent": 1, "outline": [52,40,84,32,84,68,56,68]},
    {"role": "ear", "form": "bark", "parent": 1, "outline": [164,32,196,40,192,68,164,68]},
    {"role": "eye", "form": "detail", "parent": 1, "outline": [88,72,100,72,100,84,88,84]},
    {"role": "eye", "form": "detail", "parent": 1, "outline": [148,72,160,72,160,84,148,84]},
]}}
moved = lib.edit(z, "bear head", move=[8,-12])
before, after = lib.expand(z), lib.expand(moved)
```

## Reproduction

Run the [inventory protocol](COVERAGE.md#reproduce-the-audit) from latent_programs in the research checkout with the local image and annotation caches. Retain the previous directory for comparison. This study reused the unchanged rule outputs, recomputed the four changed families on every original frame and checked complete integration from scratch in three modes on 106 photos. The full observer also ran on the original 35 and seven other photos. JavaScript compiled 4,768 automatic and 33,850 reference bindings across separate archives. Of 12 saved examples, nine agree exactly between the full observer and the structural benchmark. On the three empty examples, the observer retains a horizontal boundary, plus one panel in 63648. These have no semantic role. The reference archive is for evaluation only.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.compare_audits "$previous" "$out" "$out/comparison.json"
python3 -B -m shared_vocab.audit_profiles "$out"
python3 -B -m shared_vocab.audit_profiles "$out" --angle
python3 -B -m shared_vocab.probe_profiles "$out" cache/coverage/all.json
python3 -B -m shared_vocab.audit_sky "$out"
python3 -B -m shared_vocab.probe_feline "$out"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```
