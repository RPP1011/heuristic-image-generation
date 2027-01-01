# Kites and aircraft formations

[Current audit](../run/shared_vocab/flight.json) · [Previous audit](CENSUS.md) · [Scoring protocol](COVERAGE.md)

In COCO 94632 the first trial called six planes kites. The revised rule finds nine aircraft, each with its own fuselage and two linked wings. Moving the rightmost aircraft also moves its wings. The other eight keep their positions. Eight aircraft have individual references and all eight match. The ninth looks like a plane on visual inspection and still counts as an unmatched prediction.

## What the score measures

Each of 33,078 non-crowd objects in 4,932 local COCO photographs can match once per test, in its own class, at intersection over union of at least 0.50. A joint hit requires the same prediction to match the same object on its box and visible mask. The last column uses integer coordinates projected back from the saved editable latent. Reviewed regions, crowd groups, supplied geometry and rejected rules receive no individual detection credit.

| Test | Previous hits | Current hits | Recall | Precision of 2,902 | JSON hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 1,797 | 1,864 | 5.64% | 64.23% | 1,851 |
| Visible mask | 1,628 | 1,695 | 5.12% | 58.41% | 1,688 |
| Both | 1,511 | 1,576 | 4.76% | 54.31% | 1,565 |

Joint recall rose from 4.57% and precision from 53.49%. Automatic and integer replay both gained 65 matches and lost none against their respective baselines. Comparing the current measurements directly to their rounded versions, 23 matches disappeared and 12 appeared. Saved JSON achieves 4.73% joint recall and 53.93% precision.

There are 1,326 unmatched predictions, 31,502 missed objects and 1,722 photos with no visible name. Seven photos gained their first visible name. Of 1,863 photos with individual predictions, 1,153 have a joint match and 91 match every annotated individual without extras. Unannotated objects, parts and backgrounds remain open even there.

The model predicts 43 of the 80 classes. Missing classes account for 7,308 misses. For another 19,622 objects the right class is absent in the photo's automatic predictions. Too few predictions in the right class and photo account for 3,593 more. That leaves at most 979 recoverable through placement, visibility or assignment alone. Holding class counts fixed limits recall to 2,555/33,078 or 7.72%.

| Photos | Count | Objects | Earlier hits | Current hits | New predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 35 | 240 | 42 | 42 | 0 |
| Lowest prior coverage | 35 | 874 | 0 | 4 | 5 |
| Development | 3,200 | 21,101 | 927 | 974 | 54 |
| Reserved for the first trial | 1,662 | 10,863 | 542 | 556 | 18 |

The priority gains all come from COCO 90566. The other 34 priority photos still have no joint match. Additional review regions remain at 44/441 for the original set, 12/239 for the omissions review and 17/58 for the earlier wing review. Of the 331 previously reviewed crowds, 79 overlap same-class predictions and two reach half coverage. The three explicit group predictions produce one passing box and zero passing masks.

## Selection and errors

After the original 35 and the first 35 in the previous queue, the split assigned 3,200 photos to development and 1,662 to a first check. The evidence package contains the exact lists in experiments/aisle/splits.json. The first trial gained 58 matches in 92 additions across the full collection. Only six of 30 additions in the reserved partition passed. All six were kites. The later aircraft rule used an error discovered there. The final 14 gains in 18 additions in that partition are a development result. Earlier experiments also used the collection.

Two agents separately viewed the 92 proposed locations without the scores. Both agreed with 62 labels, both rejected 21 and four had agreement on at least a partial fit. Five were uncertain or disputed. They rejected all six misclassified planes and all fifteen reserved chair and bottle proposals. Their judgments are in trial_review.json, separate from the automatic scores.

* [Chairs](banquet_shape.py) used a rolled crest above a table or repeated openings in the back. Five proposals in two development photos passed in isolation. Only four passed after insertion. In 77721 a person outline claims part of a chair. Of nine reserved predictions none passed. Lettering in 93119 and wall tiles in 92218 fooled the detector.
* [Bottles](cork_shape.py) required a neck, shoulders, label and foot. Six of seven passed in development in isolation. Three duplicated existing matches. None of six reserved proposals passed. In 92680 markings on a giraffe supplied misleading edges.
* A book survey marked 37 shelf bands in 32 of 350 development photos chosen for repeated upright edges and horizontal supports. Logistic regression and 68 shallow trees tested 24 structural measurements with an optional four channel statistics. One loose rule gave only 17 joint hits among 252 individual spines over 3,270 photos. Grouping the bands gave no passing crowd mask in the tested variants. The best overlap was 0.36.

The chair and bottle experiments remain available for tests. Neither contributes a new rule to default inference. No survey marks, fitted book weights, image identifiers, reference polygons or frozen models are inputs to the airborne rules.

## From silhouettes to pieces

[Flight selection](flight_shape.py) starts with [isolated contours](tether_shape.py) above a sustained band of rough texture or near other plausible sails. A row-wise intensity check and local median residual remove smooth gradients without requiring a particular sky color. A small contour must have an isolated rim and sufficient fill. A sail shape and open surroundings are weak evidence. A string or an attached person is never inferred from this rule. The large kite in 87327 is missed while a tiny one passes. The proposal over the water in 8058 has no matching label.

The [formation rule](formation_shape.py) resolves competition before accepting a kite. It checks silhouette concavity, reflection about candidate axes and the absence of repeated radial arms. Compatible neighbors must have similar extents, more than 0.56 overlap of normalized silhouettes and agreement on direction. Each plane supplies its own contour. A neighbor can resolve an ambiguous axis. The rule cuts the two lateral lobes away from a central strip and assigns them to the body as children. There is no fixed formation layout. The 22 by 22 comparison arrays are discarded. The [shared insertion routine](shape_search.py) preserves sibling and parent indices within the 96-piece budget.

The new rules added 51 matches among 62 kites and 14 among 15 airplanes. Across all rules there are 51/303 matched kites and 38/205 matched airplanes. The aircraft gains came from just three photos. In 100746 the wing polygons sometimes enclose the rear stabilizers. In 91667 the jets are visible but the smoke and much of the crowd are absent. Object-level overlap cannot establish part accuracy.

## Checks and limitations

* In 94632, 100746 and 91667 the respective joint counts were eight, four and two. Removing the wings or disconnecting their parent links reduced each count to zero, before and after integer quantization. All 45 polygons retained nonzero area. Twenty had at least one adjacent repeated vertex after rounding.
* In six independent edits, the selected body and both wings, or the single selected kite, moved by the requested displacement. Every unrelated transform stayed fixed. The automatic latent contains only sparse geometry. Decoded scenes omit much of the environment.
* Before merging with other classes, reflection retained all 77 proposals and gave 64 joint matches. An intensity gain of 10% kept 72 original boxes with 60 matches across all resulting proposals. Mild Gaussian blur kept 56 and gave 53 matches. Retention compares boxes at overlap of 0.50 after reversing a reflection.
* Across 24 generated arrangements of three shapes per type, an early version called all 72 stars and all 72 crosses airplanes. Rejecting rotational symmetry for airplanes alone reassigned many to kites. A second rejection at the shared decision excluded all tested stars, crosses, disks and rectangles while retaining 72 diamonds as kites and 72 aircraft as planes. These are design controls with repeated backgrounds.
* The evaluation uses the structure-only path with a 160-pixel working frame and source detail where available. The new pass scanned all 4,932 frames on local CPU in about four seconds with three workers after cache load, reusing earlier measurements. A fresh integrated replay reproduced all three audit modes on 104 photos including every changed scene and both priority sets. The full Observer reproduced eight of twelve example latents exactly. Two other scenes added canopy proposals. Airborne pieces agreed in eleven of twelve. In 91667 some vertical coordinates differ by one unit between frame conversions.
* JavaScript validation read all 4,932 automatic latents and reported 10,712 named pieces. A named piece can be a part or a surface. The individual prediction count used for precision is 2,902.

## Manual control

This code bypasses perception. Moving the body should translate both wings while leaving the kite fixed. Remove the two parent fields and the same edit should move only the body.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"form": "metal", "role": "airplane",
         "outline": [60,100,101,100,106,104,101,108,60,108]},
        {"form": "paper", "role": "aircraft_wing", "parent": 0,
         "outline": [78,100,83,76,90,76,88,100]},
        {"form": "paper", "role": "aircraft_wing", "parent": 0,
         "outline": [78,108,88,108,90,132,83,132]},
        {"form": "fabric", "role": "kite",
         "outline": [166,42,181,60,166,82,151,60]},
    ]},
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "airplane", move=[24, 8]))
```

From latent_programs, run `python3 -B -m unittest shared_vocab.test_formation_shape shared_vocab.test_tether_shape shared_vocab.test_banquet_shape shared_vocab.test_cork_shape`. See the [audit protocol](COVERAGE.md) for the study data and reference requirements. The evidence package includes separate automatic and reference archives, both score tables, trial records and the review sheets. Unpacking the runtime alone is sufficient for the manual control.
