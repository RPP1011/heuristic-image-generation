# Shoulders, beds, cars and tableware

[Inventory and class breakdown](../run/shared_vocab/flank.json) · [Preceding run](STRIDE.md) · [Audit protocol](COVERAGE.md)

In 13783 the new rule locates a seated man. The first torso estimate covered the bowl on his desk, costing a previously correct detection. The revised layer order keeps the bowl visible and independently editable. The man's arms are missing, his body extends through the desk and his outline still fails both tests.

## Measured results

Count an automatic proposal once against an individual same-class COCO object at intersection over union of at least 0.50. Score the box and the visible mask after occlusion independently. A joint match requires the same prediction and reference in both assignments. Recall uses 33,078 objects and precision uses 1,890 predictions. Every split has informed development. Accuracy on unseen photographs remains unknown.

| Test | Previous hits | Current hits | Recall | Precision | Saved integer hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,085 | 1,178 | 3.56% | 62.33% | 1,175 |
| Visible mask | 975 | 1,050 | 3.17% | 55.56% | 1,047 |
| Both | 898 | 968 | 2.93% | 51.22% | 968 |

No previous measured hit was lost. Reading the saved integer geometry loses eight joint matches and gains eight others. Of 4,932 photos, 765 contain a joint match. In 65 photos every individual reference passes with no extra individual-object proposals. This leaves parts, backgrounds, crowds and objects outside the annotation vocabulary untested by that count. Among 83 newly named photos, 40 have a joint match. Ten others lost their only labels, all unmatched. A total of 2,734 remain unnamed, including 4,065 people, 699 chairs, 628 cars and 627 books. The 49 categories with no predictions contain 11,596 objects.

In the original 35, the automatic detector matched 37 boxes, 34 masks and 33 joint targets out of 240. The only new match is a supporting surface in 3093 where the distinction between table and counter is ambiguous. The strict supplemental review remains at 29 of 441. In a separate review of 239 regions in 24 busy photos the count rose from five to six with a newly located head in 65979. Of 331 crowd groups, three have group proposals, one passes the box test and none pass the mask test. No review marks supply detections.

## Why a second comparison helps

The [new check](flank_shape.py) shares the existing grayscale head candidates. It measures the edge directions to the left and right of the crown, shoulders and torso. It compares local strips at four scales, pairing mirrored positions and normalizing by local variation. A reflection test uncovered a half-pixel bias from even-width averaging windows. Odd windows removed that bias before the final fit.

The offline [fit](measure_flank.py) reuses 2,405 [candidate judgments](../run/shared_vocab/outline_samples.json) from 1,321 development and reserved photos, excluding the original 35. There are 592 positives, 688 negatives and 1,125 lower-ranked candidates treated as noisy negatives. No COCO annotations enter this fit. Inference combines the previous score with a regularized linear score and 192 weighted comparisons across 8,169 measurements. Only the shared [coefficients](../run/shared_vocab/flank_votes.json) are needed from this fit at inference.

* **Ranking control.** Among 7,873 available locations outside the fitting pool, test identical coarse outlines before overlap resolution. Among the top 100, adding bilateral evidence increased potential box hits from 37 to 47 and potential mask hits from 30 to 39. At 400 candidates mask hits fell from 91 to 85. This is a ranking diagnostic with repeated claims allowed. It does not count toward the table above.
* **Selection.** The average vote must reach 1.65 for cropped figures and 2.20 otherwise. The rule requires shoulders and support at adjacent scales. For uncropped figures without supported legs it retests the body at 1.12 times the head scale while keeping the original head. An isolated prior head with a strong contradiction can be removed with its children. Neighbors within 1.5 head widths protect a group. A candidate centered on a separately measured cup or bowl of comparable width is rejected. This avoids the false head on the cup in 95418.
* **Results.** The new person rule supplied 134 proposals, 75 box hits, 57 mask hits and 52 joint hits. Of these, 31 joint hits came from 78 proposals outside the fitting photos. Removing overlapping claims restored two other people in 42741 and 96496. In 80319 the head is on a real person but the body includes the chair back. In 90374 a knee was removed as a false head and the tennis player is now entirely missed.

Three agents used unmarked RGB photos with coordinate rulers to [mark 193 heads](../run/shared_vocab/flank_review.json) across 60 selected cases, including candidate additions, removals and blank controls. [One-to-one matching](audit_profiles.py) permits center error up to 35% of marked width with predicted width between 60% and 150% of the mark. Matches increased from 13 of 32 predictions to 45 of 58. Among 39 photos outside the fit, matches rose from 9 to 24 of 138 marks. Only six of the 32 multi-person scenes have two or more matches. Some small spectators and partly hidden faces are uncertain. This selected diagnostic cannot estimate population precision.

## Other searches

| Search | Original | Reflected | Mild blur | 10% brighter | Joint hits in integrated original |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Bed](bed_shape.py) | 4 | 4 | 4 | 4 | 4 |
| [Car](car_shape.py) | 3 | 3 | 1 | 4 | 3 |
| [Table](table_shape.py) | 7 | 7 | 3 | 8 | 5 |
| [Additional bowl](table_shape.py) | 4 | 4 | 0 | 4 | 4 |

The first four columns count isolated proposals per 4,932 photos. The perturbations reuse the same photos. These programmed rules support narrow configurations. Beds require a broad rail and fabric crest, finding four of 205 beds with four headboards, six pillows and one footboard. Reducing brightness by 10% also produced a false bed on a toilet. Cars need a road contact, opposite sides and a glass opening, finding three of 1,264 cars. The windshield role also covers rear glass.

Projected dish rims and exposed surrounding surfaces suggest a tabletop. In 95418 the outline cuts off a plate. All seven tables passed the isolated mask test, but only five passed after accounting for other objects in the scene. In 95023 a countertop is plausible. These uncertainties remain even when the COCO label agrees. In 29473 an older canopy rule still mislabels portions of the food.

## Editing and controls

This example bypasses perception. Move the bed by 16 units right and 8 down. Only the bed and its pillow should move. Deleting the pillow's parent link should keep it still under the same bed edit.

```python
from shared_vocab.library import Library

lib = Library()
z = {"vocabulary": lib.version, "instances": [], "structure": {"pieces": [
    {"role": "wall", "form": "paper", "outline": [8,8,248,8,248,132,8,132]},
    {"role": "bed", "form": "fabric", "outline": [60,80,184,80,211,212,36,212]},
    {"role": "pillow", "form": "paper", "parent": 1,
     "outline": [72,85,132,85,136,112,68,112]},
]}}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "bed", move=[16,8]))
```

In the automatic examples, moving the left pillow in 51277 leaves the right pillow fixed. The bed in 60213 moves both pillows and the headboard. The car in 101013 moves its glass. The bowl in 95418 moves its rim and interior while leaving both cups fixed. The person in 13783 moves the head while leaving the bowl fixed. These are checks of the programmed hierarchy. The shared decoder still draws schematic geometry. Across 18 selected examples, the full observer matched 13 structural latents exactly and 16 role sets. It omitted an audit wall in 95418 and a canopy in 96640.

## Reproduction

Use the [local inventory procedure](COVERAGE.md#reproduce-the-audit) with the same photographs. Use the previous inventory in a separate folder for the head comparison.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m shared_vocab.measure_flank /tmp/flank_votes.json
cmp /tmp/flank_votes.json run/shared_vocab/flank_votes.json
python3 -B -m shared_vocab.accuracy "$out" > "$out/accuracy.json"
python3 -B -m shared_vocab.audit_profiles "$out" --flank
python3 -B -m unittest discover -s shared_vocab -t .
node --test --test-isolation=none ../tests/*.test.mjs vocab_posters/check.test.mjs
```

All new searches ran on their eligible frames. The inventory reused unaffected records, re-encoded 208 possible changes and rescored all photographs. The head search considered 25,757 peaks. The saved coefficients rebuilt identically in about two minutes on one local CPU worker. JavaScript checked 7,003 automatic bindings and 33,850 reference bindings separately. No frozen detector, external inference or paid compute was used.
