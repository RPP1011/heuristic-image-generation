# Chair backs, filled bowls and stop signs

[Results](../run/shared_vocab/market.json) · [Previous audit](FORUM.md) · [Scoring protocol](COVERAGE.md)

## Move a bowl with its rim

This handwritten scene bypasses perception. The rim stores its parent's index. The sign has its own transform. Moving the bowl 24 units right and 8 down should move the rim with it while leaving the sign fixed. Remove the parent field and the rim stays behind. Shifts use multiples of four on the 256-unit grid.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"form": "clay", "role": "bowl", "outline": [32,112,96,112,86,140,44,140]},
        {"form": "paper", "role": "bowl_rim", "parent": 0, "outline": [32,112,40,104,88,104,96,112,88,118,40,118]},
        {"form": "oxblood", "role": "stop_sign", "outline": [158,52,182,52,198,68,198,92,182,108,158,108,142,92,142,68]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "bowl", move=[24, 8]))
```

Six measured edits exercise separate bowls, adjacent chairs, slats, a road sign, a player and a monitor. The expanded transforms of the selected family move by the requested amount. Other transforms stay fixed. This tests the bindings. It does not validate the number of slats, infer unseen surfaces or reproduce lettering in the decoder.

## What the encoder found

The structural audit uses 4,932 local COCO photographs. Each joint hit requires one automatic prediction of the right class assigned to the same individual at both bounding box and visible mask IoU of at least 0.50. The denominator is 33,078 non-crowd objects. The encoder emitted 3,098 scored predictions. The corrected scenes, crowd reviews, exploratory measurements and supplemental regions receive no credit.

| Test | Previous hits | Current hits | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Bounding box | 1,974 | 2,006 | 6.06% | 64.75% |
| Visible mask | 1,804 | 1,838 | 5.56% | 59.33% |
| Both on the same object | 1,680 | 1,712 | 5.18% | 55.26% |
| Both after integer JSON replay | 1,668 | 1,700 | 5.14% | 54.87% |

Full precision and replay each gained 32 matches with zero earlier joint matches lost relative to the corresponding previous run. Rounding the current geometry loses 25 matches and gains 13. The encoder matched at least one object in 1,217 photos, up from 1,196. Only 96 photos match every individual without extra scored predictions. Even these can lack structural parts and backgrounds. There are 1,680 photos without a visible name.

The original 35 photos remain at 42 of 240. The next 35 came from the previous low-coverage queue excluding the original set. They went from zero to five of 831 across four photos. The other 4,862 IDs were sorted and shuffled with Python seed 512861. The first 3,200 gained 18 and the remaining 1,662 gained nine, reaching 573 of 11,074. These are development results. Earlier work used this collection, and the final rule choices took the full comparison into account. This audit does not establish generalization to new photos.

## Isolating each change

| Change applied to previous scenes | Added predictions | Joint gains | Joint losses |
| --- | ---: | ---: | ---: |
| Small stop signs | 14 | 14 | 0 |
| Backrests | 6 | 5 | 0 |
| Filled bowls | 10 | 7 | 0 |
| Frame order alone | 0 | 5 | 0 |
| Three object rules together | 30 | 26 | 0 |
| Object rules plus order | 30 | 32 | 0 |

The extra match in the combined run is a new bowl hidden by a collage frame in 88282. The detected outline passes in isolation. Adding the anonymous frame hides it. Restoring the same outline in front of the frame restores the match. An earlier spurious person in another cell remains. Across the other frames the visibility fix recovers four people and one monitor. It does not create additional person predictions.

* [Stop signs](wayside_shape.py) use red contrast to propose contours at source resolution. Eight corners must fit an affine octagon and a shared four-glyph check must pass. The earlier 160-pixel search missed small signs. In 98639 two additional signs match alongside the existing large one. In total 24 of 46 now match. Off-color, rectangular and unreadable signs remain difficult.
* [Backrests](seatback_shape.py) use a repeated pitch ending at a rail or a pair of crests with a separating gap and support below. No occupant is required. The tabletop in 97219 conceals the legs. The new search finds two of 13 chairs there. The 77721 kitchen produces three stools and two matches. No new chair fired on the reserved subset. Blur removed the pilot gains.
* [Filled bowls](serving_shape.py) use partial arcs, edge normals, radial profiles and variation inside the rim. The rule measures a contrast between filling and wall. It still accepts a package label in 3703 and a broccoli floret in 98044. In 96973 three of five bowls match. Each owns a rim and interior.
* [Depth](panel_order.py) changes order for a convex, anonymous, childless panel enclosing a whole independent family. The family's extent must span at least a tenth of the image's long side and its bounding area at least one percent of the panel. Named foreground objects retain their relative order. The separate foliage control below uses direct evidence of visible letters.

## Experiments kept out of the default

The [book search](volume_shape.py) added 16 predictions with five matches. The candidate actually accepted in 10136 still failed after every covering layer was removed. A different rejected spine passed after reordering. This is evidence for failures in both candidate selection and visibility. Fixing only one does not recover that book.

The whole-body trial fit an inspectable linear classifier on local oriented gradients with 3,534 augmented positive windows from earlier manual body marks and two rounds of hard negatives. The 331 source photos with eligible marks came from the 3,200 development photos. COCO classes and masks were used for scoring only. The trial scanned 13 scales, checked for an independently supported head and tested adjacent figures with similar heights. The high-score variant added 102 people, gained 24 matches and lost one. The adjacent-figure variant added 90, gained 29 and lost none. Only four of 26 additions on reserved photos matched. Giraffe legs, zebra stripes and shop displays can supply repeated vertical shapes. Both trials use the previous audit as the starting point. Neither contributes to the default score.

## Remaining errors

Only 43 of 80 categories have a prediction. Of the 31,366 missed individuals, 7,308 belong to absent categories, 19,326 lack a prediction of that class in that photo, 3,704 exceed the local count and 1,028 remain after those limits. Perfect placement with the same labels and counts could match at most 2,740. There are 1,386 unmatched predictions. People account for 1,024 of 9,181 matches possible in that class. Of 1,466 photos with multiple people, only 205 match more than one person.

The 441 supplemental regions have 52 matches, 354 missing roles, 22 failed localizations and 13 parent mismatches. The earlier review of 331 crowds classified 209 as clear, 108 as uncertain and 14 as mismatched. Existing predictions overlap 83 groups and cover half the region in three. Overlap does not verify recognition of the crowd. Neither review improved this round.

## Reproduction and live checks

From `latent_programs/`, run the focused controls and package the runtime.

```sh
python3 -m unittest shared_vocab.test_{coverage,scene_checks,panel_order,seatback_shape,serving_shape,wayside_shape,volume_shape,octagon_shape}
python3 -m shared_vocab.release runtime.zip
```

The audit keeps earlier measurements fixed, adds RGB passes on all 4,932 sources and recomputes assignments and visible masks. The earlier 2,000 photos have only a reduced frame. Another 2,932 have the local original as well. The historical scripts in the evidence archive use those local caches. The code that proposes geometry receives image arrays and earlier inferred pieces. Only the evaluation code consults target instances. The shared JavaScript compiler accepted all 4,932 automatic scenes. The 4,932 corrected scenes were compiled separately. Fresh integrated inference agreed with the cached latents in all three modes for 97 distinct photos, including every changed photo, both 35-photo sets and 44138.

The separate live encoder can find different surfaces at native resolution. In 98639 and 101180 the first live run placed a foliage polygon over legible letters. Both missing matches returned after moving an unattached foliage estimate behind the sign when it covered the measured lettering center. Repeating the structural audit produced byte-identical scene records across all 4,932 photos, so the two live recoveries earn no additional audit credit. On 11 selected examples the live encoder now reproduces every audited joint match and the selected object outlines and parent geometry. Six full latents agree exactly. Five differ in other pieces. These 11 comparisons do not measure live accuracy on the entire dataset.

The code, experimental weights, split, manual controls and failure examples are in the evidence archive. The standard runtime excludes the experimental whole-body weights. All processing was local on CPU.
