# Which shape rules transfer?

A person behind a counter can have a recognizable head and shoulders without a visible stance. In COCO 55398 the [earlier detector](SELECTION.md#where-the-next-empty-results-fail) found four possible heads but could not support a torso. Both people now have separate roots with attached heads. The [edit test](test_directional.py) moves the first root by (8, −8) and checks every expanded transform. Its head follows. The second person and the unrelated panels stay fixed.

This is a low-recall, supervised shape detector. Its output is tentative. It is unsuitable for automatic labeling of new training data.

## What changed in inference

1. [Verify existing proposals](shape_checks.py) by testing for an edge across the predicted body outline, checking the stance and rejecting long straight sides. Check the joint between a chair back and its seat, or the inset and thickness of the armrest. Neither class is evidence for the other.
2. [Search for shoulders](upper_shape.py) independently on either side of a possible head. Allow a shoulder to be cut by the frame.
3. [Scan for recurring directions](directional.py) at 13 possible head diameters, limited by frame size. Each cell contributes a signed weight for each of six edge orientations, with local contrast normalization. The first vote table proposes peaks. The second compares them to recurring lookalikes. Fit a torso against shoulder edges and add legs only where there is stance evidence.
4. [Merge proposals](shape_search.py) in camera coordinates. After duplicate suppression the default requires a shoulder score of at least 0.99, or both a repeat score of 1.30 and a combined directional score of 3.50 for the respective new searches. These are raw scores. Only earlier proposals that pass verification bypass these cutoffs. Whole rejected families are dropped and attachment indices are remapped.

Check the measurements in `source.json` for a directional root. They include the repeat vote, shoulder support and separate crown, neck and torso contributions to the combined score. The latent contains shared forms, roles, polygon coordinates and parent indices. Measurements, vote grids, photos, search scores and masks stay out of it. The independent paths take grayscale. They can still respond to shadows. There is a separate pre-existing color rule for partial arms and wrists.

### What is learned

The [manual supervision](../run/shared_vocab/marked_crowns.json) comprises 71 approximate head centers and diameters in 54 of 240 development photographs viewed at a 160-pixel long side. Empty lists supply background windows. Unmarked people can contaminate the negatives. None of the 240 is in a transfer split. Nine are in the original 35, so those 35 are development examples. Photo 55398 is outside the 240.

[Measurement code](measure_directions.py) compares positive and background means, accounts for covariance using a regularized linear solve, then repeats this with matched and unmatched peaks. It mirrors positive examples and quantizes the two tables in units of 1/512. The [shared tables](../run/shared_vocab/direction_rules.json) contain 1,728 signed integers, 12 × 12 × 6 twice. These data-derived weights require landmark supervision. Geometry fitting, decision thresholds and feature definitions are programmed. There is no gradient descent, pretrained model, COCO label file or filename lookup in image inference. Recomputing the tables in this environment reproduced the file byte for byte.

## Checks on photographs

[Results by stage and split](../run/shared_vocab/generalization.json) compare the independent monochrome searches alone. Each method sees the same unpadded frame. The comparison excludes catalog matching, unrelated room rules, the RGB wrist rule and decoder quality. Category labels and annotations enter scoring after predictions. Match visible root and descendant footprints to non-crowd COCO instances by one-to-one assignment at IoU ≥ 0.5. Score boxes and masks independently, before rounding the latent. A photo counts once if there is at least one match, even in a crowd.

| Split | Photos with people | Earlier box hit photos | Current box hit photos | Earlier mask hit photos | Current mask hit photos |
|---|---:|---:|---:|---:|---:|
| Development, 636 | 297 | 18 | 38 | 18 | 36 |
| Original 35, included in development | 11 | 6 | 7 | 5 | 6 |
| Reserved, 1,364 | 669 | 36 | 72 | 32 | 68 |
| Additional, 600 | 331 | 21 | 34 | 14 | 27 |
| Confirmation, 400 | 213 | 10 | 24 | 5 | 19 |
| Three disjoint evaluation groups | 1,213 | 67 | 130 | 51 | 114 |

The reserved group combines the previous 222 and 1,142 checks. Earlier work has examined those groups. The broad search was evaluated on those and another 600 images before adopting stricter cutoffs from development comparisons. A five-size resampling check on development did not improve the ranking. The final 400 were set aside before the stricter cutoffs were evaluated. This last group is the strongest check of the choice. All groups come from local COCO train2017 caches, with possible exposure in unrelated experiments.

| Independent person paths on the 2,364 evaluation photos | Predictions | Box matches | Unmatched | Mask matches | Photos with a box hit |
|---|---:|---:|---:|---:|---:|
| Earlier geometry | 276 | 73 | 203 | 54 | 67 |
| Add verification | 142 | 49 | 93 | 42 | 43 |
| Add paired shoulders | 206 | 72 | 134 | 62 | 66 |
| Add broad directional votes | 434 | 187 | 247 | 155 | 168 |
| Apply stricter thresholds, current default | 316 | 143 | 173 | 121 | 130 |

The default gains 85 photos and loses 22. Of 1,213 photos containing people, 1,004 have no final person proposal and another 79 have only poor localizations. Instance recall remains 143 of 4,182 people. The main problem is getting plausible parts into the scene in the first place. A false positive can also pass a box test. In 93685 the previous upright pose over a bent surfer had 0.68 box IoU but only 0.36 mask IoU. The new check rejects it.

In the [400-photo controls](../run/shared_vocab/shape_controls.json), contrast inversion retained all 24 person box hit photos. Horizontal reflection retained only 17, gaining five others. This is photo-level consistency. It does not establish that the same individuals or outlines survived.

In the complete observer on the original 35, the number with no labels fell from 24 to 23. The changes were the two people in 55398 and a third rider proposed in 38808. In 55398 both boxes pass but just one mask passes. A broad directional proposal on the food in 47178 disappears with the stricter cutoffs. The child in profile in 63648 is still missed.

## Failed transfer experiments

Across the evaluation groups there are 270 photos with 733 chairs. Verification reduced chair proposals from 44 to 30. **Zero** matched in either version. [Slats ending at a rail](seat_shape.py) added four box matches on development and four false positives elsewhere. [Paired supports below a seat](support_study.py) gave two box matches on development and nine false positives elsewhere. [The support report](../run/shared_vocab/seat_support.json) records every proposal. Both experiments are disabled by default. The COCO 44138 couch is separate from category 62.

### Trying the same recipe on cat faces

The [cat probe](face_probe.py) is isolated from the encoder. From other photos we supplied [29 visual estimates](../run/shared_vocab/marked_cat_faces.json) of the midpoint between the eyes and the width across the cheeks. Fourteen came from development and 15 from the next 800 photos in the shuffled shard. We also used 240 development backgrounds. No image from the original 35 or the three person evaluation groups contributed to these tables. The assay uses at most one prediction per photo. The full cat mask is a permissive check on the proposed eye midpoint. A point on a paw can pass, so this is weaker than a face localization test.

The full grid, using the same two cutoffs as for human heads, made no predictions. Limiting the vote to the eight central columns of the top eight rows and lowering the initial peak threshold from 1.04 to 0.70 exposed a serious false positive problem. A finer directional test centered on the face used marked positives and the five strongest responses per unmarked development photo, excluding the original 35. We measured its peak over three offsets per axis and three scales. The cutoff of 1.87 just exceeds the strongest unmarked development response. We also report 1.80.

| Photos | Containing cats | Initial centers inside a cat / predictions | Finer check ≥ 1.80 | Finer check ≥ 1.87 |
|---|---:|---:|---:|---:|
| Original 35 | 6 | 1 / 8 | 1 / 1 | 1 / 1 |
| Other 2,364 | 110 | 33 / 668 | 7 / 45 | 5 / 30 |
| Additional 1,132 after choosing the checks | 42 | 7 / 329 | 0 / 9 | 0 / 4 |

[Results](../run/shared_vocab/cat_probe.json) include the failure on the last split. Visual review confirmed a convincing match on 82568, along with mistakes on food, people and round objects elsewhere. The cat experiment does not add a label or a renderable part. Those 23 blank outputs remain blank.

## Repeat the studies

Run in the research checkout from `latent_programs/`. The local caches contain 2,000 exports under `cache/inverse_frames` and 2,932 photos under `cache/contours`. The latter use the sorted paths shuffled with Python seed 9301. The first 600 and next 400 are evaluation groups, the next 800 supplied extra cat examples, and the final 1,132 are reserved for the last cat check. No new photos were downloaded. These were local CPU experiments with no Runpod spend. Scoring needs orjson and the original COCO train2017 annotation archive. The compact runtime can encode and replay without the caches or annotations.

```sh
export OPENBLAS_NUM_THREADS=1
archive=cache/knowledge/annotations.zip
python3 -B -m shared_vocab.measure_directions /tmp/votes.json
cmp /tmp/votes.json run/shared_vocab/direction_rules.json
python3 -B -m shared_vocab.generalize_study "$archive" /tmp/results.json --summary /tmp/summary.json
python3 -B -m shared_vocab.shape_controls "$archive" /tmp/controls.json
python3 -B -m shared_vocab.support_study "$archive" /tmp/supports.json
python3 -B -m shared_vocab.face_probe "$archive" /tmp/cats.json
python3 -B -m unittest shared_vocab.test_directional shared_vocab.test_shape_checks shared_vocab.test_upper_shape shared_vocab.test_structural shared_vocab.test_seat_shape shared_vocab.test_seat_support
```
