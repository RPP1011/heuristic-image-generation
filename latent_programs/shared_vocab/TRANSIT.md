# Bowls, oranges and traffic lights

[Measurements](../run/shared_vocab/transit.json) · [Previous pass](ROAD.md) · [Matching protocol](COVERAGE.md)

The encoder finds 779 of 33,078 individual objects when the same prediction must pass both the box and visible mask tests for the same target. These results cover the 4,932 local COCO photographs. Repeated inspection and threshold selection make them development measurements. No pre-trained model, reference annotation, survey mark or file identifier supplies a prediction. Inference runs on local CPUs.

## What counts

Each test uses one-to-one matches of the same class at intersection over union of at least 0.50. The visible mask includes attached pieces and accounts for occlusion. The joint count checks the two existing assignments without rematching. Each denominator for precision includes all 1,596 automatic object proposals. Recall includes all 33,078 non-crowd instances.

| Test | Previous matches | Current matches | Precision | Recall | Matches after integer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 895 | 956 | 59.90% | 2.89% | 953 |
| Visible mask | 788 | 848 | 53.13% | 2.56% | 846 |
| Same prediction and target in both | 719 | 779 | 48.81% | 2.36% | 779 |

The current pass preserved all previous box and mask matches. Quantizing the new geometry for the editable latent lost seven joint matches and gained seven others. The measured shapes and their integer outlines can differ near a threshold.

* Of 4,932 photos, 2,019 have any visible name, including background and part names. Only 1,118 have a scored object proposal. At least one box matches in 730 photos, one mask in 666, and both on the same object in 615.
* In 59 photos every individual target has a joint match. Requiring zero extra object predictions leaves 55, unchanged from the previous pass. Neither count establishes that all parts, crowds or backgrounds are understood.
* Of 23 newly named photos, 22 gained a box and 22 gained a mask. The remaining 2,913 unnamed photos contain 17,748 targets, including 4,666 people in 1,359 photos and 804 chairs in 302 photos.
* Only 24 of 80 classes have any predictions. Across the inventory 14,748 targets belong to the missing classes. Another 15,022 have no same-class candidate even in the experimental search in their photo. These numbers overlap the unnamed-photo count.
* The original 35 photos remain at 35 box and 31 mask matches out of 240 objects. The supplemental audit rose from 27 to 28 of 441 correct roles with matching parent and location. The 24 busy scenes still have 5 of 239 reviewed regions matched. In 91841 a traffic light matches a COCO object but misses the particular light in the supplemental review.
* The separate crowd review has three proposed groups, one matching box and zero matching masks among 331 groups. No reviewed label contributes to detection totals.

## Which evidence helped

| Added rule | Total targets | New proposals | New boxes | New masks |
| --- | ---: | ---: | ---: | ---: |
| Filled bowl | 666 | 20 | 17 | 17 |
| Group of round fruit labeled orange | 319 | 42 | 26 | 25 |
| Signal housing at two scales | 427 | 18 | 18 | 18 |

**Bowl.** Fit an ellipse to the edge of a raised lip. Check evidence on both sides and texture inside. Reject broad decorative bands. Give each rim its own interior child so that both follow the bowl. Two bowls in 29323 match. Four small or occluded ones in 55398 still fail. Plates in 89947 and 90322 remain ambiguous. The earlier side view retains four proposals.

**Fruit.** Local edge normals vote for centers. Test boundary closure, shading consistent with a convex surface, contacts and relative sizes. Refining radii against the edge raised the box count from 24 to 26 and mask count from 24 to 25 at fixed proposal count. This rule relies on lighting. It cannot reliably distinguish round fruits. In 90432 it calls an apple an orange. In 47907 all six boxes match, while the separate review marks 21 fruit. Among 87 photos with oranges, 15 failed the edge search, 51 the dome test, 12 the grouping test and three the consistency check. Just six passed.

**Traffic lights.** Look for three to five regularly spaced visors along a continuous housing, or a framed aperture. In 98501, preferring closer repeated edges recovers five visors in place of three. With a 160-pixel long side, 252 missed targets were narrower than three pixels or shorter than eight. A second 320-pixel scan is available for 2,932 photos. Merging all distinct candidates gave 24 matches from 32 proposals, including false positives on a bridge, a letter, a road sign and bricks. Require an existing signal or at least one finer candidate scoring 0.6 or more in the frame. Suppress duplicate centers while retaining neighboring housings. This adds eight matches to the 13 from the coarse pass, including three more in 90777. The cutoff was selected on development data. A perfect score on 21 predictions covers only 4.92% of 427 targets.

**Monitor stand.** Require opposing edges below the case and a wider foot. A shelf in 82229 continued past the potential base, so the rule checks the lateral extent. Two stands pass, including 3823 where measured overlap with the reviewed part is 0.644. Both survive mirroring, mild blur and 10% gain with the case fixed. This tests the support search separately from upstream display detection.

## Controls and limitations

Standalone results below are box hits / mask hits / proposals. They precede interactions with unrelated pieces. The bowl row covers only the added rule. The signal row includes both scales and the earlier face-on test.

| Rule | Original | Mirrored | Blurred | 10% gain |
| --- | ---: | ---: | ---: | ---: |
| Bowl | 17 / 17 / 20 | 17 / 17 / 21 | 10 / 10 / 11 | 14 / 14 / 16 |
| Orange | 26 / 25 / 42 | 26 / 25 / 42 | 14 / 13 / 26 | 21 / 22 / 37 |
| Signal | 21 / 21 / 21 | 21 / 21 / 21 | 17 / 17 / 20 | 19 / 19 / 24 |

The separate 320-pixel pass produced six box matches out of 13 bowls and two out of five oranges. These extra scans are excluded from inference. Large candidate batches exposed an OpenCV row limit in the radial sampler. The regression test uses 2,000 candidates.

Reviewers saw shuffled unmarked photographs with rulers. These samples included predictions and controls, so their match rates cannot estimate population recall. The [review marks](../run/shared_vocab/transit_review.json) stay outside inference.

| Reviewed role | Photos | Marks | Predictions | Box matches | After replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bowl rim attached to a bowl | 35 | 38 | 21 | 19 | 19 |
| Orange | 20 | 142 | 42 | 36 | 36 |
| Signal housing | 25 | 51 | 18 | 16 | 15 |

Of nine matched housings with visible visors, eight had the right nonzero count. The independent fruit marks and COCO disagree. The main table keeps COCO scoring throughout.

**Failed vehicle fit.** Manual examples from unmarked photos supplied 37 near-frontal or rear cars, 17 side views and 21 buses. Fit three directional gradient templates with hard negatives. Re-rank windows with 96 learned comparisons of contrast and edges. On the same 2,332 photos outside fitting, the strongest 100 windows per view overlapped a corresponding box at least halfway in 11, 2 and 13 cases before re-ranking and 14, 2 and 12 after. This ranking permits repeated targets. The vehicle experiment stays out of the encoder.

## An edit without the encoder

Move the bowl and its rim. The chair should stay fixed. Removing the rim's parent link should leave it fixed as well.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "bowl", "form": "clay",
     "outline": [32,64,48,48,112,48,128,64,112,104,96,112,64,112,48,104]},
    {"role": "bowl_rim", "form": "paper", "parent": 0,
     "outline": [32,64,48,48,112,48,128,64,112,80,48,80]},
    {"role": "chair", "form": "wood", "outline": [168,96,212,96,212,172,168,172]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "bowl", move=[16,8]))
```

Five measured scenes test moving the monitor in 3823, the left bowl in 29323, a single orange in 47907, the middle visor in 98501 and one signal in 90777. Unrelated pieces remain fixed. The decoded scenes are schematic and omit many objects.

## Reproduce

Follow the [inventory instructions](COVERAGE.md#reproduce-the-audit) for the image cache, automatic archive and replay. Then run these commands from the latent_programs directory.

```sh
python3 -B -m shared_vocab.accuracy "$out" > "$out/accuracy.json"
python3 -B -m shared_vocab.audit_transit "$out"
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```

We scanned each new detector across all 4,932 frames and reused unchanged results from the previous pass, re-encoding 71 frames directly. Fresh three-mode checks agreed on 157 of 157 frames including the original 35. The full observer using the largest available input produced identical latents for nine of 17 examples and identical role sets for 15. It omitted the orange role in 48273 and the wall in 100016. Input scale matters. The JavaScript compiler checked 6,198 automatic named bindings and 33,850 separate reference bindings.
