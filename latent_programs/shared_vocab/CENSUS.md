# Finding distant people in crowded scenes

[Full audit](../run/shared_vocab/census.json) · [Previous audit](TABLEWARE.md) · [Scoring protocol](COVERAGE.md)

In COCO 95409 the encoder previously located one person in the ski crowd. It added three more figures. Two passed both localization tests. Ten annotated people are still missing. You can move the rightmost figure, including its head, independently of the other three. This change improves detection of an existing object type. It adds no new category or learned body shape.

## Automatic scores

Across 4,932 photos each test matches same-class predictions to individual objects one to one, at intersection over union of at least 0.50. A joint hit requires the same prediction and reference to pair in both tests. The last column measures replay of the integer coordinates written to the editable JSON. Crowd and review labels are excluded.

| Test | Previous hits | Current hits | Recall of 33,078 | Precision of 2,825 | JSON hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,761 | 1,797 | 5.43% | 63.61% | 1,784 |
| Visible mask | 1,595 | 1,628 | 4.92% | 57.63% | 1,620 |
| Both | 1,480 | 1,511 | 4.57% | 53.49% | 1,500 |

Joint recall rose from 4.47% and precision fell from 53.82%. All previous joint matches survived. Integer replay gained 30 over the earlier 1,470 with no losses. Comparing the new unrounded measurements directly with the rounded scene, 23 matches disappeared and 12 appeared.

The encoder still misses 31,567 objects and produces 1,314 unmatched predictions. It never predicts 38 of the 80 classes, accounting for 7,611 misses. For a further 19,450 objects there is no prediction of the right class in that photo, including 57 with experimental candidates only. An additional 3,536 misses are unavoidable given current counts in the right class and frame. The remaining 970 could in principle be recovered by perfect placement, visibility and matching. Even that would give only 2,481/33,078 or 7.50% recall.

There are 1,729 photos without any visible name, 3,091 without a scored object proposal and 3,802 without any joint match. Of 13 newly named photos, three gained a joint match. Only 89 photos have every annotated individual matched with no extra predictions. Parts, backgrounds and subjects outside the annotation set remain open in those photos too.

| Subset in this trial | Photos | Objects | Earlier joint hits | Current joint hits | Added predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 35 | 240 | 42 | 42 | 0 |
| Lowest coverage | 26 | 705 | 0 | 1 | 3 |
| Survey | 2,853 | 17,795 | 832 | 838 | 19 |
| Tuning | 520 | 3,930 | 175 | 183 | 11 |
| Reserved | 1,498 | 10,408 | 431 | 447 | 42 |

The 35 original scenes remain at 44/441 additional review regions. The other two reviews stayed at 12/239 and 17/58. Among 331 crowd regions, 79 overlap automatic detections in the same class and two have at least half their area covered. Of three explicit group predictions, one passes for its box and none for its mask.

## Do additional people actually match?

The number of matched people increased from 925 to 956 out of 9,181. Of 1,466 photos containing multiple annotated people, 188 now have two or more matched people, up from 177. These photos account for 29 of the 31 new matches. The two other gains were in single-person photos. Across all photos 703 now have at least one matched person, up from 688. The encoder also proposed five more people in photos with no individually annotated person.

The new pass added 75 people across 69 photos. Of the 44 failures, four pass when scored alone and two more reach 0.50 raw box overlap but still fail in isolation. Another 20 have raw box overlap from 0.10 up to 0.50 and 13 below 0.10. Five lack a person reference. Raw extent includes both the head and body before accounting for occlusion.

Two agents independently reviewed the 75 new proposals without seeing the scores. Both saw a person at 59 proposals, including all 31 joint matches. They agreed on plausible head and body placement for 44 and rejected 13 as entirely spurious. Three were uncertain or disputed. Among the 44 failed predictions they saw a person at 28, with plausible placement for 15. The remaining errors include a hydrant, a motorcycle and locomotive lights. No visual judgment changes the score.

The reserved subset gained 16 joint matches from 42 proposals. The previous head survey covered 598 of these photos and contributed to earlier development. Restricting this check to the other 900 photos gives seven gains from 19 proposals. Other components have used the same collection. These are development measurements.

## What changed in the encoder

The [new search](census_shape.py) asks whether a crown and shoulders still resolve on a different sampling grid. It uses grayscale before resizing, mirrors the image and measures eleven possible head widths. It limits the long side to 650 pixels for larger inputs and 200 for small inputs, with at most 1.3 times enlargement. The best fourteen separated peaks above 2.67 go to the [existing head and torso checks](gait_shape.py). Each proposal carries a local edge score, head score, distance to the bottom and horizontal shift. Mapping the center back reverses the sign of the shift and accounts for rounding of both frame dimensions.

A candidate needs the head score plus 0.65 times the edge score in excess of 3.65 to reach 1.5. The visible height below the head center must reach 4.5 head diameters. Estimated head widths under 1.6 pixels in the working frame are rejected. Above four pixels the source image must also support the existing [stance check](march_shape.py) at the candidate's foot position. The score uses local measurements and has no probabilistic calibration. People with bent or foreshortened bodies are a known weakness.

A passing figure gets the existing tapered outline with a separate head attached to the torso. The [insertion function](gait_shape.py) checks each against prior and newly accepted heads and preserves prior foreground ownership. The same parent links and 96-piece limit apply. Each additional person uses at most 19 vertices across two pieces. Only the observations change. No new appearance, mask, detector weights or photographic cutouts enter the scene.

In tuning I compared calls at 448, 292 and 650 pixels on the long side, with the latter two reflected. I also tested a bonus for compatible head peaks appearing in more than one pass. At an evidence threshold of 1.5 the pooled version gave 11 new matches among 35 additions. The 650 pass on its own gave 10 among 24. The size and height checks kept 10 among 18, then the stance check kept 8 among 11. These observations informed selection. Tuning precision overstates the evidence for transfer. The 1,498 reserved photos stayed separate from selection in this trial, but the earlier detectors used this collection in development.

## Why the full-body search was rejected

Three agents reviewed separate shuffled batches of 300 whole photographs, first drawing boxes and then checking overlays. The [new survey](../run/shared_vocab/census_marks.json) contains 1,247 visible-person boxes in 420 photos. Crowd boundaries, reflections and truncated bodies were sometimes ambiguous. The earlier [small-person survey](../run/shared_vocab/near_marks.json) contributed 831 further boxes after excluding the priority photos. Neither source is exhaustive. No COCO boxes entered the fits.

I tried a grid of 14 rows and seven columns over eight grayscale measurements, including opposing diagonal contrast, horizontal and vertical energy and contrast relative to the immediate surround. At each of 16 heights the classifier checked combinations of thresholds in shallow trees. A reflected sample swapped diagonal channels. Two further rounds of fitting used the highest-scoring windows far from the survey marks as difficult negatives. Missing survey marks can make some of these false negatives. All fits used local CPU resources.

The first version used 1,953 survey photos and 204 final trees. The second used 2,853 photos, better grid alignment, tighter spatial tolerance, fewer threshold bins and 320 trees. The final training sample included 6,732 positive and 79,872 negative windows. The differences combine several changes. This experiment cannot attribute a change to additional images alone.

For an equal search budget I compared the roughly 320 highest-scoring tuning proposals from each fit before duplicate filtering. Both used the same tapered decoder outline. The smaller fit gave 15 joint matches out of 316 isolated predictions and only 8 additions among 288 after merging. The larger gave 22 out of 311 but only 7 among 283 after merging. The strongest candidates frequently identified people already represented. Windows, signs and a motorcycle fork also looked like upright bodies. Separate checks of the crown and stance on the first fit gave 10 useful additions among 116 at a trial cutoff. Neither classifier runs in the encoder. Their experiments and raw scores remain in the audit evidence.

## Looking at the priority photos

In 92462 the figure behind the cattle matches a person with box overlap 0.7324 and visible mask overlap 0.7120. Eleven other annotated people remain unaccounted for. In 90744 the figure falls over the produce stand beside the shopper. In 87207 the proposed figure is much larger than a nearby pedestrian. Their best unoccluded box overlaps are only 0.133 and 0.046 respectively.

A diagnostic intervention took the reference giving the highest box overlap in each of these photos. It supplied the center, size and aspect to a single isolated tapered figure and kept the decoder fixed. Both previously failed pairs passed, with visible mask overlaps 0.523 and 0.735. This tests whether an outline can work at a supplied position. It does not identify the cause of every miss or verify the identity of an ambiguous peak. The three supplied cases receive no automatic credit.

## Crowd references

Three reviewers looked at all 331 reference overlays in 312 whole photographs. Each group went to one reviewer with the class and highlighted region, without the automatic predictions. Of the references, 209 clearly showed multiple plausible members, 108 were uncertain and 14 had apparent conflicts. The reviewers described 130 rows, 71 clusters, 101 scattered groups and 29 indistinct groups. These are judgments about the references only. I rechecked the 14 disputed overlays. They include a bird region overlapping shoppers, a person region tracing a kite tail and a fork region covering people beside a cake. The [review notes](../run/shared_vocab/census_groups.json) retain all assessments.

All 331 group records were identical to the local COCO train2017 archive. A second implementation using cumulative run ends agreed pixel for pixel with column-major decoding. All 331 metadata boxes agree with the coordinate spans of the decoded support. Their widths and heights exclude the final pixel when treated as pixel counts. On 307 groups the decoded area differs from the metadata area. All comparisons retain the original mask pixels. A group must pass as a group. Individual overlap cannot certify it or raise individual recall.

## Test one edit by hand

The left and right people use the same forms. The head of the right person is attached by its zero-based parent index. Moving that person moves both pieces. The left figure stays still. Remove the last parent field and the last head stays still as well.

```python
from shared_vocab.library import Library
lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"form": "fabric", "role": "person",
     "outline": [64,79,78,72,92,79,96,116,90,177,66,177,60,116]},
    {"form": "skin", "role": "person_head", "parent": 0,
     "outline": [69,62,74,56,82,56,87,62,86,72,78,77,70,72]},
    {"form": "fabric", "role": "person",
     "outline": [164,79,178,72,192,79,196,116,190,177,166,177,160,116]},
    {"form": "skin", "role": "person_head", "parent": 2,
     "outline": [169,62,174,56,182,56,187,62,186,72,178,77,170,72]}
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "right person", move=[24, 0]))
```

## Controls and reproducibility

Five edits of measured scenes moved just the chosen person and linked head. Other people, the ceiling and the signal retained their coordinates where present. Removing the head's parent in the hand-written control breaks the shared movement. The edits check the binding. They do not establish that a figure is present or that it has the correct body shape.

The new pass found no figures in 240 controls divided evenly among flat fields, bands, grids, rings, noise and shuffled inputs. A second test checked whether each of the 75 accepted heads reappeared among the new rule's raw candidates after changing the source. After reversing the geometric change, one-to-one head box overlap of at least 0.50 recovered 75 with no change, 66 after multiplying intensity by 1.1, 46 after a 3 by 3 Gaussian blur at sigma 0.55, and 43 after horizontal reflection. The comparison uses a common large coordinate grid since the pixel overlap helper clamps areas below one. This is a check of repeatability on selected heads before merging. It cannot measure precision or recall under perturbations.

The new rule saw only source pixels. The study uses the same mixture of small frames and local COCO images as before. To recover the split, remove the previous queue's first 26 photos and the original 35, then shuffle the sorted union of additional, confirmation and extension IDs in the remaining data with Python Random seed 46271. Use the first 900 for the new survey, the next 520 for tuning and the last 1,498 for transfer. The other 1,953 photos belong to the earlier survey. The 26 priority cases also informed diagnostics.

We scanned all 4,932 sources for the new rule and reused earlier rule outputs for scoring. The rule returned 465 candidates in 356 photos before merging. Fresh integrated inference reproduced the three audit modes on all 127 distinct changed, original and priority photos. The JavaScript validator read all 4,932 automatic scenes with 10,605 names. Names include structural parts and background and are distinct from scored objects.

The standard Observer and the controlled audit produced identical scenes for four of twelve example photos. Four ordinary runs added roles such as foliage or wall. Head and person coordinates matched exactly in eleven. The remaining case, 90344, differed by at most one coordinate unit. Both outputs are retained where they differ. The main scores refer to the controlled audit.

The three-scale trial took 285 seconds on two CPU workers. Reusing those 581 fine scans, the remaining 4,351 scans took 509 seconds on four workers including loading and contention. The larger discarded body fit took 325 seconds. No paid services were used. The scores, raw candidate diagnostics, review judgments and experiment scripts are in the evidence archive. Running the full study also requires the local photo cache and earlier study outputs.

From the latent_programs directory, run the focused tests and recompute scores from the extracted evidence directory.

```sh
python3 -B -m unittest shared_vocab.test_census_shape shared_vocab.test_gait_shape
python3 -B -m shared_vocab.accuracy /workspace/selection/census
```
